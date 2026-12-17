#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <mavros_msgs/msg/param_event.hpp>
#include <rcl_interfaces/msg/parameter_type.hpp>
#include <rcl_interfaces/srv/get_parameters.hpp>
#include <rclcpp/rclcpp.hpp>

namespace clover_core
{

// MAVROS 2.16 get_parameters reads its local cache. Never pull, set, or
// request anything from PX4. This is a prerequisite for the EV exception
// only. It cannot identify the axis of an odometry reset.
class EvProfile
{
  using Clock = std::chrono::steady_clock;
  using Get = rcl_interfaces::srv::GetParameters;
  using Client = rclcpp::Client<Get>;
  using Event = mavros_msgs::msg::ParamEvent;
  using Type = rcl_interfaces::msg::ParameterType;

  struct Entry
  {
    const char * name;
    uint8_t type;
    double expected;

    bool matches(const rcl_interfaces::msg::ParameterValue & value) const
    {
      if (value.type != type) return false;
      if (type == Type::PARAMETER_INTEGER) {
        return value.integer_value == static_cast<int64_t>(expected);
      }
      // PX4 REAL32 is widened to a ROS double. Accept the exact decimal
      // specification or its binary32 representation, without a tolerance.
      return value.double_value == expected ||
             value.double_value == static_cast<double>(static_cast<float>(expected));
    }
  };

  static constexpr std::array<Entry, 9> entries{{
    {"EKF2_AID_MASK", Type::PARAMETER_INTEGER, 26},
    {"EKF2_HGT_MODE", Type::PARAMETER_INTEGER, 2},
    {"SENS_IMU_MODE", Type::PARAMETER_INTEGER, 1},
    {"EKF2_MULTI_IMU", Type::PARAMETER_INTEGER, 0},
    {"MAV_ODOM_LP", Type::PARAMETER_INTEGER, 0},
    {"EKF2_EVP_NOISE", Type::PARAMETER_DOUBLE, 0.10},
    {"EKF2_EVA_NOISE", Type::PARAMETER_DOUBLE, 0.08726646},
    {"EKF2_RNG_NOISE", Type::PARAMETER_DOUBLE, 0.10},
    {"EKF2_EV_DELAY", Type::PARAMETER_DOUBLE, 0.0},
  }};

  static bool matches(const Get::Response & response)
  {
    if (response.values.size() != entries.size()) return false;
    for (std::size_t i = 0; i < entries.size(); ++i) {
      if (!entries[i].matches(response.values[i])) return false;
    }
    return true;
  }

  struct Cache
  {
    // The telemetry callbacks take this lock only for local state. ROS
    // discovery, requests and responses never run under it.
    std::mutex mutex;
    bool connected{false};
    uint64_t revision{0};
    Clock::time_point valid_until{};

    void invalidate_locked()
    {
      ++revision;
      valid_until = {};
    }

    void observe(const Event & event)
    {
      for (const auto & entry : entries) {
        if (event.param_id != entry.name) continue;
        std::lock_guard lock(mutex);
        // A single event can revoke approval but cannot grant or extend it.
        if (connected && (!entry.matches(event.value) || valid_until <= Clock::now())) {
          invalidate_locked();
        }
        return;
      }
    }

    // Only the wall timer accesses the request state. At most one read is
    // outstanding, including when a service is advertised but never replies.
    Client::SharedPtr client;
    rclcpp::Subscription<Event>::SharedPtr events;
    std::optional<Client::FutureAndRequestId> pending;
    Clock::time_point deadline{}, next{};
    uint64_t request_revision{0};

    void discard()
    {
      if (pending) {
        client->remove_pending_request(pending->request_id);
        pending.reset();
      }
    }

    void update()
    {
      using namespace std::chrono_literals;
      const auto now = Clock::now();
      bool online;
      uint64_t current;
      {
        std::lock_guard lock(mutex);
        online = connected;
        current = revision;
      }
      if (current != request_revision) {
        discard();
        request_revision = current;
        next = now + 250ms;  // coalesce events from a MAVROS parameter refresh
      }
      if (!online) return;
      if (!client->service_is_ready() || events->get_publisher_count() != 1) {
        discard();
        std::lock_guard lock(mutex);
        valid_until = {};
        return;
      }
      if (pending) {
        bool ok = false;
        if (now < deadline) {
          if (pending->future.wait_for(0s) != std::future_status::ready) return;
          auto response = pending->future.get();
          ok = response && matches(*response);
          pending.reset();
        } else {
          discard();
        }
        {
          std::lock_guard lock(mutex);
          if (connected && request_revision == revision) {
            valid_until = ok ? now + 6s : Clock::time_point{};
          }
        }
        next = now + (ok ? 4s : 15s);
      } else if (now >= next) {
        auto request = std::make_shared<Get::Request>();
        for (const auto & entry : entries) request->names.emplace_back(entry.name);
        deadline = now + 1s;
        pending.emplace(client->async_send_request(request));
      }
    }
  };

public:
  EvProfile(rclcpp::Node & node, const std::string & service, const std::string & topic)
  {
    cache_->client = node.create_client<Get>(service, rclcpp::ParametersQoS());
    cache_->events = node.create_subscription<Event>(
      topic, rclcpp::ParameterEventsQoS(),
      [weak = std::weak_ptr<Cache>(cache_)](Event::ConstSharedPtr event) {
        if (auto cache = weak.lock()) cache->observe(*event);
      });
    timer_ = node.create_wall_timer(std::chrono::milliseconds(200), [cache = cache_]() {
        try {
          cache->update();
        } catch (const std::exception &) {
          std::lock_guard lock(cache->mutex);
          cache->valid_until = {};
          cache->next = Clock::now() + std::chrono::seconds(15);
        }
      });
  }

  void connection(bool connected, bool new_connection)
  {
    std::lock_guard lock(cache_->mutex);
    if (new_connection || connected != cache_->connected) cache_->invalidate_locked();
    cache_->connected = connected;
  }

  bool confirmed() const
  {
    std::lock_guard lock(cache_->mutex);
    return cache_->connected && Clock::now() < cache_->valid_until;
  }

private:
  std::shared_ptr<Cache> cache_{std::make_shared<Cache>()};
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace clover_core
