"""ROS 1 private parameters in the process-local compatibility store."""

import unittest
from unittest.mock import Mock

from clover_compat_runtime._runtime import _CompatRuntime


class PrivateParameterTests(unittest.TestCase):
    def setUp(self):
        self.runtime = _CompatRuntime()

    def use_node(self, prefix):
        node = Mock(spec=["get_fully_qualified_name", "has_parameter", "get_parameter"])
        node.get_fully_qualified_name.return_value = prefix
        node.has_parameter.return_value = False
        self.runtime._node = node
        self.runtime._param_node = node
        self.runtime._param_prefix = prefix
        return node

    def test_preinit_no_implicit_node(self):
        rt = self.runtime
        self.assertIsNone(rt.get_param("~time", None))
        with self.assertRaises(KeyError):
            rt.get_param("~time")
        for value in (False, None, 0):
            rt.set_param("~time", value)
            self.assertTrue(rt.has_param("~/time"))
            self.assertIs(rt.get_param("~/time"), value)
            rt.delete_param("~/time")
            rt.delete_param("~time")
            self.assertFalse(rt.has_param("~time"))
        self.assertIsNone(rt._node)
        self.assertIsNone(rt._spin_thread)

    def test_private_parameter_namespace(self):
        rt = self.runtime
        self.use_node("/demo/first")
        rt.set_param("~time", True)
        if rt.get_param("/demo/first/time", False) is not True:
            self.fail("Private parameter did not resolve under the running node")
        rt.set_param("/time", 42)
        self.assertEqual(rt.get_param("time"), 42)
        self.assertIs(rt.get_param("~/time"), True)
        rt.set_param("~/nested/count", 0)
        self.assertEqual(rt.get_param("/demo/first/nested/count"), 0)
        self.use_node("/demo/second")
        self.assertFalse(rt.has_param("~time"))
        self.assertFalse(rt.has_param("~nested/count"))
        self.assertEqual(rt.get_param("/time"), 42)
        rt.set_param("/demo/second/time", False)
        self.assertIs(rt.get_param("~time"), False)
        rt.delete_param("~/time")
        self.assertFalse(rt.has_param("/demo/second/time"))
        self.assertTrue(rt.has_param("/demo/first/time"))

    def test_declared_parameter_shadow(self):
        rt = self.runtime
        node = self.use_node("/ns/check")
        node.has_parameter.side_effect = lambda name: name == "gain"
        node.get_parameter.return_value.value = 7
        self.assertTrue(rt.has_param("~gain"))
        self.assertEqual(rt.get_param("/ns/check/gain"), 7)
        self.assertFalse(rt.has_param("/ns/check2/gain"))
        rt.set_param("/ns/check/gain", 0)
        self.assertEqual(rt.get_param("~/gain"), 0)
        rt.delete_param("~gain")
        self.assertEqual(rt.get_param("~gain"), 7)
        self.assertEqual(node.get_parameter.call_count, 2)

    def test_shutdown_keeps_local_values_without_native_calls(self):
        rt = self.runtime
        node = self.use_node("/ns/closing")
        rt.set_param("~parallel", 2)
        rt.signal_shutdown()
        node.has_parameter.side_effect = AssertionError("Node retired")
        node.get_fully_qualified_name.side_effect = AssertionError("Node retired")
        rt.set_param("/public", 1)
        self.assertEqual(rt.get_param("/public"), 1)
        self.assertEqual(rt.get_param("~/parallel"), 2)
        self.assertFalse(rt.has_param("~missing"))
        self.assertIsNone(rt.get_param("~/missing", None))
        rt.delete_param("/ns/closing/parallel")
        self.assertFalse(rt.has_param("~parallel"))
