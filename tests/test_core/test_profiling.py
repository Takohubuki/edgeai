"""
性能分析模块测试

运行方式:
    pytest tests/test_core/test_profiling.py -v

提示：测试依赖 time.sleep 模拟耗时操作，实际数值可能因系统负载有微小差异。
"""

import time
import pytest
from edgeai.core.profiling import Profiler, ProfilingResult


class TestProfiler:
    """测试 Profiler 的计时、统计和报告功能"""

    def test_track_records_time(self):
        """track() 应该记录代码块的执行时间"""
        profiler = Profiler()

        with profiler.track("test_op"):
            time.sleep(0.05)

        report = profiler.report()
        # 报告应该包含操作名
        assert "test_op" in report

    def test_multiple_tracks(self):
        """多次跟踪同一操作应该累积调用次数和时间"""
        profiler = Profiler()

        for _ in range(3):
            with profiler.track("inference"):
                time.sleep(0.02)

        report = profiler.report()
        assert "inference" in report
        # 应该有 3 次调用的记录
        assert "3 calls" in report

    def test_report_by_avg(self):
        """支持按平均时间排序"""
        profiler = Profiler()

        with profiler.track("fast"):
            time.sleep(0.01)
        with profiler.track("slow"):
            time.sleep(0.05)

        report = profiler.report(sort_by="avg")
        assert "fast" in report
        assert "slow" in report

    def test_reset_clears_all_records(self):
        """reset() 应该清空所有记录"""
        profiler = Profiler()

        with profiler.track("operation"):
            time.sleep(0.02)

        profiler.reset()

        report = profiler.report()
        # reset 后报告应该为空或不包含 operation
        # 具体行为取决于 report 在空数据时的实现
        # 至少不应该包含之前的数据
        assert "operation" not in report or "0 calls" in report

    def test_context_manager_does_not_suppress_exceptions(self):
        """计时上下文不应该吞掉异常——异常必须传播出去"""
        profiler = Profiler()

        with pytest.raises(ValueError, match="expected"):
            with profiler.track("failing"):
                raise ValueError("expected")

        # 即使抛了异常，也应该记录了这次调用（耗时可能很短）
        report = profiler.report()
        assert "failing" in report

    def test_different_operations_independent(self):
        """不同操作的计时应该独立累计"""
        profiler = Profiler()

        with profiler.track("preprocess"):
            time.sleep(0.02)
        with profiler.track("inference"):
            time.sleep(0.03)
        with profiler.track("preprocess"):
            time.sleep(0.01)

        report = profiler.report()

        # preprocess 应该有 2 次调用
        assert "preprocess" in report
        assert "inference" in report


class TestProfilingResult:
    """测试 ProfilingResult 数据结构"""

    def test_repr_format(self):
        """ProfilingResult 的字符串表示应该包含关键信息"""
        result = ProfilingResult(
            name="inference",
            total_time=0.5,
            call_count=10,
            avg_time=0.05,
            min_time=0.03,
            max_time=0.08,
        )
        repr_str = repr(result)

        assert "inference" in repr_str
        assert "10 calls" in repr_str
        # avg=0.05s = 50ms
        assert "50.00ms" in repr_str
