import unittest

from LIE.sample_loading import load_sample


class LoadingTest(unittest.TestCase):
    def test_all_unreadable_stop_after_one_pass(self):
        attempts = []

        def fail(index):
            attempts.append(index)
            raise KeyError("missing_field")

        with self.assertRaisesRegex(RuntimeError, "2000 samples") as error:
            load_sample(fail, 1999, 2000, True)
        self.assertIsInstance(error.exception.__cause__, KeyError)
        self.assertEqual(attempts, [1999, *range(1999)])

    def test_wrap_to_next_readable(self):
        def read(index):
            return {0: "ok"}[index]

        with self.assertWarnsRegex(RuntimeWarning, "Skipped 2"):
            self.assertEqual(load_sample(read, 1, 3, True), "ok")
        self.assertEqual(load_sample(read, -3, 3, True), "ok")

    def test_strict_mode_and_allocation_failure_do_not_retry(self):
        for failure, skip in ((KeyError(), False), (MemoryError(), True)):
            attempts = []

            def fail(index):
                attempts.append(index)
                raise failure

            with self.assertRaises(type(failure)):
                load_sample(fail, 1, 3, skip)
            self.assertEqual(attempts, [1])

    def test_empty_dataset_and_invalid_index(self):
        for index, size in ((0, 0), (2, 2), (-3, 2)):
            with self.assertRaises(IndexError):
                load_sample(self.fail, index, size, True)
