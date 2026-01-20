"""
Hardware latency model.

This module defines how many *cycles* each operation takes, based on:
- op name (load/compute/store/sync)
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
from typing import Dict

from system_config import SysConfig


@dataclass(frozen=True)
class OpLatencyResult:
    cycles: int
    detail: str = ""


class HwLatencyModel:
    """Latency model returning integer cycles for each op."""

    def __init__(self, sys_cfg: SysConfig):
        self.sys_cfg = sys_cfg

    def op_latency_cycles(
        self,
        op: str,
        op_param: Dict[str, int],
        *,
        mem_queue_depth: int = 0,
    ) -> OpLatencyResult:
        op = op.lower()

        if op == "load":
            # out_size is interpreted as number of cache lines / units to load
            out_size = int(op_param.get("out_size", 0))
            base = int(self.sys_cfg.load_base)
            per = int(self.sys_cfg.load_per_line)
            qpen = int(self.sys_cfg.queue_penalty) * int(mem_queue_depth)
            cycles = base + per * out_size + qpen
            return OpLatencyResult(cycles=cycles, detail=f"load: base {base} + per {per}*{out_size} + qpen {qpen}")

        if op == "store":
            # in0_size is interpreted as number of cache lines / units to store
            in0 = int(op_param.get("in0_size", 0))
            base = int(self.sys_cfg.store_base)
            per = int(self.sys_cfg.store_per_line)
            qpen = int(self.sys_cfg.queue_penalty) * int(mem_queue_depth)
            cycles = base + per * in0 + qpen
            return OpLatencyResult(cycles=cycles, detail=f"store: base {base} + per {per}*{in0} + qpen {qpen}")

        if op == "compute":
            # A simple compute proxy: tiles ~ max(in0,in1,out)
            in0 = int(op_param.get("in0_size", 0))
            in1 = int(op_param.get("in1_size", 0))
            out = int(op_param.get("out_size", 0))
            tiles = max(in0, in1, out)
            per_tile = int(self.sys_cfg.compute_per_tile)
            cycles = per_tile * tiles
            return OpLatencyResult(cycles=cycles, detail=f"compute: {per_tile}*tiles({tiles})")

        if op == "matmul_q_tp_heads" or op == "matmul_k_tp_heads" or op == "matmul_v_tp_heads" \
            or op == "matmul_score_local" or op == "matmul_atten_local" or op == "matmul_oproj_partial" \
                or op == "matmul_upproj_col_tp" or op == "matmul_dwnproj_partial":
            # A simple compute proxy: tiles ~ max(in0,in1,out)
            in0 = int(op_param.get("in0_size", 0))
            in1 = int(op_param.get("in1_size", 0))
            out = int(op_param.get("out_size", 0))
            tiles = max(in0, in1, out)
            per_tile = int(self.sys_cfg.compute_per_tile)
            cycles = per_tile * tiles
            return OpLatencyResult(cycles=cycles, detail=f"compute: {per_tile}*tiles({tiles})")

        if op == "softmax_local":
            # A simple compute proxy: tiles ~ max(in0,in1,out)
            in0 = int(op_param.get("in0_size", 0))      
            in1 = int(op_param.get("in1_size", 0))
            out = int(op_param.get("out_size", 0))
            tiles = max(in0, in1, out)
            per_tile = int(self.sys_cfg.compute_per_tile)
            cycles = per_tile * tiles
            return OpLatencyResult(cycles=cycles, detail=f"compute: {per_tile}*tiles({tiles})")

        if op == "ccl_allgather":
            # A simple compute proxy: tiles ~ max(in0,in1,out)
            in0 = int(op_param.get("in0_size", 0))      
            in1 = int(op_param.get("in1_size", 0))
            out = int(op_param.get("out_size", 0))
            tiles = max(in0, in1, out)
            per_tile = int(self.sys_cfg.compute_per_tile)
            cycles = per_tile * tiles
            return OpLatencyResult(cycles=cycles, detail=f"compute: {per_tile}*tiles({tiles})")

        if op == "sync":
            # Barrier itself has no intrinsic work here; waiting is modeled by the simulator.
            return OpLatencyResult(cycles=0, detail="sync: 0 cycles (barrier wait handled by simulator)")

        # Unknown op: treat as 0 cycles, but keep a breadcrumb
        return OpLatencyResult(cycles=0, detail=f"unknown op '{op}' => 0")
