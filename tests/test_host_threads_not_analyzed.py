import unittest

from nsys2prvmetrics import (
    NOT_ANALYZED_REASONS, host_threads_not_analyzed, not_analyzed_summary,
    not_analyzed_minor_text,
)


THREADS = {
    # TASK 1: driver process without GPU streams; TASK 2: GPU process with
    # a driving thread and a helper thread.
    'host': ['THREAD 1.1.1', 'THREAD 1.2.1', 'THREAD 1.2.2', 'THREAD 1.2.3'],
    'gpu_tasks': {2},
    'labels': [('THREAD 1.1.1', 'THREAD 1.1.1'),
               ('THREAD 1.2.1', 'THREAD 1.2.1'),
               ('THREAD 1.2.2', 'pt_autograd_0'),
               ('THREAD 1.2.3', 'THREAD 1.2.3')],
}


class HostThreadsNotAnalyzedTest(unittest.TestCase):

    def test_reasons(self):
        calls = {'THREAD 1.1.1': 194650.0, 'THREAD 1.2.1': 1708400.0,
                 'THREAD 1.2.2': 500.0}
        result = host_threads_not_analyzed(THREADS, ['THREAD 1.2.1'], calls)
        self.assertEqual([e['thread'] for e in result],
                         ['THREAD 1.1.1', 'THREAD 1.2.2'])
        self.assertEqual(result[0]['reason'], 'no_gpu_streams')
        self.assertAlmostEqual(result[0]['cuda_calls_s'], 0.19465)
        self.assertEqual(result[1]['reason'], 'not_host_unit')
        self.assertEqual(result[1]['label'], 'pt_autograd_0')
        for entry in result:
            self.assertIn(entry['reason'], NOT_ANALYZED_REASONS)

    def test_threads_without_calls_are_not_listed(self):
        self.assertEqual(
            host_threads_not_analyzed(THREADS, ['THREAD 1.2.1'],
                                      {'THREAD 1.2.1': 10.0}), [])


    def test_minor_threads(self):
        # Runtime 10 s: 1 % = 0.1 s. THREAD 1.2.2 (0.0005 s) is minor.
        calls = {'THREAD 1.1.1': 194650.0, 'THREAD 1.2.1': 1708400.0,
                 'THREAD 1.2.2': 500.0}
        result = host_threads_not_analyzed(THREADS, ['THREAD 1.2.1'], calls,
                                           runtime=10e6)
        self.assertEqual([e['minor'] for e in result], [False, True])
        listed, count, seconds = not_analyzed_summary(result)
        self.assertEqual([e['thread'] for e in listed], ['THREAD 1.1.1'])
        self.assertEqual(count, 1)
        self.assertAlmostEqual(seconds, 0.0005)
        self.assertIn('1 more host thread with less than 1% of the runtime',
                      not_analyzed_minor_text(count, seconds))

    def test_without_runtime_nothing_is_minor(self):
        calls = {'THREAD 1.2.2': 500.0}
        result = host_threads_not_analyzed(THREADS, ['THREAD 1.2.1'], calls)
        self.assertFalse(result[0]['minor'])


class NotAnalyzedHiddenInReportTest(unittest.TestCase):
    """Decided with the POP assessment team (2026-11-30): the host threads
    that are not Host units are not shown in the report (only in the
    standard output)."""

    def test_not_in_execution_domains_view(self):
        from interactiveplots import _build_execution_domains_section
        metrics_result = {'host_threads_not_analyzed': {'b1': [
            {'thread': 'THREAD 1.1.1', 'label': 'THREAD 1.1.1',
             'cuda_calls_s': 0.19465, 'reason': 'no_gpu_streams',
             'minor': False}]}}
        out = _build_execution_domains_section(
            [], [], {}, {}, ['b1'], ['T1'], '',
            metrics_result=metrics_result)
        self.assertNotIn('Host threads not analyzed', out)
        self.assertNotIn('THREAD 1.1.1', out)


if __name__ == '__main__':
    unittest.main()
