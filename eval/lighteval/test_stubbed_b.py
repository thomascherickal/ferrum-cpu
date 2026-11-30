"""ferrum_model.py, ferrum_tasks.py and make_task_data.py's CLI guard against fake `lighteval`"""
import unittest

from test_stubbed_support import *  # noqa: F401,F403



class UsageTest_2(UsageTestBase):
    def test_make_task_data_usage_exits(self):
        with mock.patch.object(sys, "argv", ["make_task_data.py"]):
            with self.assertRaises(SystemExit) as e:
                runpy.run_path(os.path.join(HERE, "make_task_data.py"), run_name="__main__")
        self.assertIn("usage", str(e.exception))
        # sys.exit(<message>) is a failing exit status; 0 or None would be success.
        self.assertNotIn(e.exception.code, (0, None))


if __name__ == "__main__":
    unittest.main()
