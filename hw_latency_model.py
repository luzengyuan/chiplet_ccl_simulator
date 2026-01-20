"""Hardware latency model.

This module defines how many *cycles* each operation takes, based on:
- op name (load/compute/store/sync + LLM ops + CCL ops)
- op parameters (in0_size, in1_size, out_size, sync_id)
- system configuration (SysConfig)

Notes:
- The SysConfig numbers in system_config.json are treated as *cycles*.
- Time conversion is done by the simulator using per-core frequency:
    ns = cycles / GHz
  because 1 cycle at 1 GHz is 1 ns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

from system_config import SysConfig


@dataclass(frozen=True)
class OpLatencyResult:
    cycles: int
    detail: str = ""


class HwLatencyModel:
    """Latency model returning integer cycles for each op.

    Refactor note:
    - Each op's latency is defined in its own method (e.g., _lat_load).
    - op_latency_cycles() is a thin dispatcher.
    """

    _MATMUL_OPS = {
        "matmul_q_tp_heads",
        "matmul_k_tp_heads",
        "matmul_v_tp_heads",
        "matmul_score_local",
        "matmul_atten_local",
        "matmul_oproj_partial",
        "matmul_upproj_col_tp",
        "matmul_dwnproj_partial",
    }

    def __init__(self, sys_cfg: SysConfig):
        self.sys_cfg = sys_cfg

        # Exact-match dispatch table.
        self._dispatch: Dict[str, Callable[[Dict[str, int], int], OpLatencyResult]] = {
            "load": self._lat_load,
            "store": self._lat_store,
            "compute": self._lat_compute,
            "softmax_local": self._lat_softmax_local,
            "ccl_allgather": self._lat_ccl_allgather,
            "sync": self._lat_sync,
        }

    def op_latency_cycles(
        self,
        op: str,
        op_param: Dict[str, int],
        *,
        mem_queue_depth: int = 0,
    ) -> OpLatencyResult:
        """Return the op latency in cycles."""
        op_l = op.lower()

        # 1) Exact op handlers
        fn = self._dispatch.get(op_l)
        if fn is not None:
            return fn(op_param, mem_queue_depth)

        # 2) LLM matmul-like ops
        if op_l in self._MATMUL_OPS:
            return self._lat_matmul(op_l, op_param, mem_queue_depth)

        # 3) Other CCL ops (future-proof): ccl_* bucket
        if op_l.startswith("ccl_"):
            return self._lat_ccl_generic(op_l, op_param, mem_queue_depth)

        # 4) Unknown
        return self._lat_unknown(op_l, op_param, mem_queue_depth)

    # -----------------
    # Helpers
    # -----------------
    @staticmethod
    def _get_int(op_param: Dict[str, int], key: str, default: int = 0) -> int:
        try:
            return int(op_param.get(key, default))
        except Exception:
            return default

    def _tiles(self, op_param: Dict[str, int]) -> int:
        in0 = self._get_int(op_param, "in0_size", 0)
        in1 = self._get_int(op_param, "in1_size", 0)
        out = self._get_int(op_param, "out_size", 0)
        return max(in0, in1, out)

    # -----------------
    # Per-op latency functions
    # -----------------
    def _lat_load(self, op_param: Dict[str, int], mem_queue_depth: int) -> OpLatencyResult:
        # out_size is interpreted as number of cache lines / units to load
        out_size = self._get_int(op_param, "out_size", 0)
        base = int(self.sys_cfg.load_base)
        per = int(self.sys_cfg.load_per_line)
        qpen = int(self.sys_cfg.queue_penalty) * int(mem_queue_depth)
        cycles = base + per * out_size + qpen
        return OpLatencyResult(cycles=cycles, detail=f"load: base {base} + per {per}*{out_size} + qpen {qpen}")

    def _lat_store(self, op_param: Dict[str, int], mem_queue_depth: int) -> OpLatencyResult:
        # in0_size is interpreted as number of cache lines / units to store
        in0 = self._get_int(op_param, "in0_size", 0)
        base = int(self.sys_cfg.store_base)
        per = int(self.sys_cfg.store_per_line)
        qpen = int(self.sys_cfg.queue_penalty) * int(mem_queue_depth)
        cycles = base + per * in0 + qpen
        return OpLatencyResult(cycles=cycles, detail=f"store: base {base} + per {per}*{in0} + qpen {qpen}")

    def _lat_compute(self, op_param: Dict[str, int], mem_queue_depth: int) -> OpLatencyResult:
        # A simple compute proxy: tiles ~ max(in0,in1,out)
        tiles = self._tiles(op_param)
        per_tile = int(self.sys_cfg.compute_per_tile)
        cycles = per_tile * tiles
        return OpLatencyResult(cycles=cycles, detail=f"compute: {per_tile}*tiles({tiles})")

    def _lat_matmul(self, op_name: str, op_param: Dict[str, int], mem_queue_depth: int) -> OpLatencyResult:
        # Same proxy as compute; kept behavior consistent.
        tiles = self._tiles(op_param)
        per_tile = int(self.sys_cfg.compute_per_tile)
        cycles = per_tile * tiles
        return OpLatencyResult(cycles=cycles, detail=f"{op_name}: {per_tile}*tiles({tiles})")

    def _lat_softmax_local(self, op_param: Dict[str, int], mem_queue_depth: int) -> OpLatencyResult:
        # Same proxy as compute; kept behavior consistent.
        tiles = self._tiles(op_param)
        per_tile = int(self.sys_cfg.compute_per_tile)
        cycles = per_tile * tiles
        return OpLatencyResult(cycles=cycles, detail=f"softmax_local: {per_tile}*tiles({tiles})")

    def _lat_ccl_allgather(self, op_param: Dict[str, int], mem_queue_depth: int) -> OpLatencyResult:
        # Placeholder proxy model; easy to replace with BW/lat model later.
        tiles = self._tiles(op_param)
        per_tile = int(self.sys_cfg.compute_per_tile)
        cycles = per_tile * tiles
        return OpLatencyResult(cycles=cycles, detail=f"ccl_allgather: {per_tile}*tiles({tiles})")

    def _lat_ccl_generic(self, op_name: str, op_param: Dict[str, int], mem_queue_depth: int) -> OpLatencyResult:
        # Default handler for any other ccl_* op.
        tiles = self._tiles(op_param)
        per_tile = int(self.sys_cfg.compute_per_tile)
        cycles = per_tile * tiles
        return OpLatencyResult(cycles=cycles, detail=f"{op_name}: {per_tile}*tiles({tiles})")

    def _lat_sync(self, op_param: Dict[str, int], mem_queue_depth: int) -> OpLatencyResult:
        # Barrier itself has no intrinsic work here; waiting is modeled by the simulator.
        return OpLatencyResult(cycles=0, detail="sync: 0 cycles (barrier wait handled by simulator)")

    def _lat_unknown(self, op_name: str, op_param: Dict[str, int], mem_queue_depth: int) -> OpLatencyResult:
        # Unknown op: treat as 0 cycles, but keep a breadcrumb
        return OpLatencyResult(cycles=0, detail=f"unknown op '{op_name}' => 0")
