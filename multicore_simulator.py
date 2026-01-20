"""Multi-core discrete-event simulator.

Inputs:
- system_config.json: system parameters (via SysConfig)
- command_stream.json: per-core operation list (via program_loader_v1.load_command_stream)

Outputs:
- chiplet_behavior.csv: timeline of each core's operations

Run:
  python multicore_simulator.py \
    --system /mnt/data/system_config.json \
    --commands /mnt/data/command_stream.json \
    --out /mnt/data/chiplet_behavior.csv

Design choices:
- Simulation timebase is nanoseconds (float).
- Each op's cycles are computed by HwLatencyModel; then converted to ns using:
    ns = cycles / core_freq_ghz
  because 1 cycle at 1 GHz is 1 ns.
- sync is a barrier keyed by sync_id; only cores that *have that sync_id* participate.
"""

from __future__ import annotations

import argparse
import os
import csv
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union

from program_loader_v1 import Program, ProgramKey, load_command_stream
from system_config import SysConfig
from hw_latency_model import HwLatencyModel

import chiplet_behavior_plot as cbp

@dataclass
class LaneState:
    """State for a runnable lane (core or interface)."""
    lane_id: int
    pc: int = 0
    t_ns: float = 0.0
    blocked_sync: Optional[int] = None
    blocked_ccl: Optional[int] = None
    ccl_seq: int = 0  # which collective instance this lane is about to execute
    mem_queue_depth: int = 0  # simplistic outstanding mem-ops counter


def _is_ccl(op: str) -> bool:
    op = op.lower()
    return op.startswith("ccl") or "ccl" in op


def _normalize_programs(
    sys_cfg: SysConfig,
    programs_in: Dict[ProgramKey, List[Program]],
) -> Tuple[Dict[int, List[Program]], Optional[int]]:
    """Map program keys to integer lane IDs.

    - Cores remain 0..num_cores-1.
    - If an "interface" lane exists, map it to lane_id == num_cores.
    """

    num_cores = int(sys_cfg.num_cores)
    programs: Dict[int, List[Program]] = {}
    iface_lane: Optional[int] = None

    for k, v in programs_in.items():
        if isinstance(k, int):
            programs[k] = v
        else:
            if str(k).lower() == "interface":
                iface_lane = num_cores
                programs[iface_lane] = v
            else:
                raise ValueError(f"Unknown non-numeric program key: {k!r}")

    # Ensure all cores exist (empty programs are allowed)
    for cid in range(num_cores):
        programs.setdefault(cid, [])

    return programs, iface_lane


def build_sync_participants(programs: Dict[int, List[Program]]) -> Dict[int, Set[int]]:
    """Map sync_id -> set(core_id) that encounter that sync."""
    sync_map: Dict[int, Set[int]] = {}
    for cid, plist in programs.items():
        for p in plist:
            if p.op.lower() == "sync":
                sid = int(p.op_param.get("sync_id", 0))
                sync_map.setdefault(sid, set()).add(cid)
    return sync_map


def build_ccl_participants(programs: Dict[int, List[Program]]) -> Dict[int, Set[int]]:
    """Map ccl_seq -> set(lane_id) participating in that collective.

    The sequence number is the *order of appearance* of CCL ops within each lane.
    Example: if each core has two ccl_allgather ops, they participate in seq 0 and seq 1.
    """

    ccl_map: Dict[int, Set[int]] = {}
    for lane_id, plist in programs.items():
        seq = 0
        for p in plist:
            if _is_ccl(p.op):
                ccl_map.setdefault(seq, set()).add(lane_id)
                seq += 1
    return ccl_map


def simulate(
    sys_cfg: SysConfig,
    programs_in: Dict[ProgramKey, List[Program]],
) -> List[Dict[str, object]]:
    """Return a list of behavior records for CSV."""

    model = HwLatencyModel(sys_cfg)

    # Normalize programs and add the optional interface lane
    programs, iface_lane = _normalize_programs(sys_cfg, programs_in)

    # Initialize lane states (cores + optional interface)
    lane_ids = sorted(programs.keys())
    lanes: Dict[int, LaneState] = {lid: LaneState(lane_id=lid) for lid in lane_ids}

    # Barrier bookkeeping
    sync_participants = build_sync_participants(programs)
    # For each sync_id: core_id -> arrival_time_ns
    sync_arrivals: Dict[int, Dict[int, float]] = {sid: {} for sid in sync_participants.keys()}

    # Shared interface collectives (CCL) bookkeeping
    ccl_participants = build_ccl_participants(programs)
    ccl_arrivals: Dict[int, Dict[int, float]] = {seq: {} for seq in ccl_participants.keys()}

    records: List[Dict[str, object]] = []

    def lane_done(s: LaneState) -> bool:
        return s.pc >= len(programs.get(s.lane_id, []))

    def lane_freq_ghz(lane_id: int) -> float:
        # Interface uses default frequency unless you add a dedicated config later.
        if iface_lane is not None and lane_id == iface_lane:
            return float(sys_cfg.default_ghz)
        return float(sys_cfg.get_core_freq(int(lane_id)))

    while True:
        # Stop if all lanes are done
        if all(lane_done(s) for s in lanes.values()):
            break

        # Pick next runnable core with minimum time
        runnable = [
            s for s in lanes.values()
            if (not lane_done(s)) and (s.blocked_sync is None) and (s.blocked_ccl is None)
        ]
        if not runnable:
            # Deadlock (e.g., someone waiting at a sync that will never complete)
            waiting_sync = {s.lane_id: s.blocked_sync for s in lanes.values() if s.blocked_sync is not None}
            waiting_ccl = {s.lane_id: s.blocked_ccl for s in lanes.values() if s.blocked_ccl is not None}
            raise RuntimeError(
                f"Deadlock: no runnable lanes. waiting_sync={waiting_sync} waiting_ccl={waiting_ccl}"
            )

        s = min(runnable, key=lambda x: x.t_ns)
        lid = s.lane_id
        p = programs[lid][s.pc]

        op = p.op.lower()
        op_param = dict(p.op_param)
        start_ns = s.t_ns
        wait_ns = 0.0

        if op == "sync":
            sid = int(op_param.get("sync_id", 0))
            participants = sync_participants.get(sid, set())
            if lid not in participants:
                # Shouldn't happen, but keep safe behavior
                end_ns = start_ns
                records.append(_mk_record(lid, s.pc, op, start_ns, end_ns, 0.0, 0.0, op_param))
                s.pc += 1
                continue

            # Arrive and block
            sync_arrivals.setdefault(sid, {})[lid] = start_ns
            s.blocked_sync = sid

            # If barrier complete, release all participants
            arrivals = sync_arrivals[sid]
            if participants.issubset(arrivals.keys()):
                release_ns = max(arrivals.values())

                # For each participant, log its wait on sync
                for rcid in participants:
                    arrival_ns = arrivals[rcid]
                    rlane = lanes[rcid]
                    # Log sync as an op with wait time
                    records.append(
                        _mk_record(
                            rcid,
                            rlane.pc,
                            "sync",
                            arrival_ns,
                            release_ns,
                            0.0,
                            max(0.0, release_ns - arrival_ns),
                            {"sync_id": sid},
                        )
                    )
                    # Advance PCs and unblock
                    rlane.pc += 1
                    rlane.t_ns = max(rlane.t_ns, release_ns)
                    rlane.blocked_sync = None

                # Reset barrier arrivals for possible re-use of same sync_id later
                sync_arrivals[sid] = {}

            # Current core already handled (it either stays blocked or got released above)
            continue

        # Shared interface collective (CCL)
        if _is_ccl(op):
            seq = int(s.ccl_seq)
            participants = ccl_participants.get(seq, set())
            if not participants:
                # No one else participates; treat as a normal op on this lane
                lat = model.op_latency_cycles(op, op_param, mem_queue_depth=s.mem_queue_depth)
                freq = lane_freq_ghz(lid)
                latency_ns = float(lat.cycles) / freq if freq > 0 else 0.0
                end_ns = start_ns + latency_ns
                records.append(_mk_record(lid, s.pc, op, start_ns, end_ns, latency_ns, 0.0, op_param))
                s.pc += 1
                s.t_ns = end_ns
                s.ccl_seq += 1
                continue

            # Arrive and block
            ccl_arrivals.setdefault(seq, {})[lid] = start_ns
            s.blocked_ccl = seq

            arrivals = ccl_arrivals[seq]
            if participants.issubset(arrivals.keys()):
                exec_start = max(arrivals.values())

                # Collectives execute on the interface lane if present, else on the latest-arriver.
                executor = iface_lane if (iface_lane is not None and iface_lane in participants) else max(participants)
                exec_lane = lanes[executor]

                # Latency modeled once (assumes the shared interface does the work)
                lat = model.op_latency_cycles(op, op_param, mem_queue_depth=exec_lane.mem_queue_depth)
                freq = lane_freq_ghz(executor)
                latency_ns = float(lat.cycles) / freq if freq > 0 else 0.0
                release_ns = exec_start + latency_ns

                for rlid in participants:
                    arrival_ns = arrivals[rlid]
                    rlane = lanes[rlid]

                    if rlid == executor:
                        # Executor: may wait until everyone arrives, then run the op
                        records.append(
                            _mk_record(
                                rlid,
                                rlane.pc,
                                op,
                                arrival_ns,
                                release_ns,
                                latency_ns,
                                max(0.0, exec_start - arrival_ns),
                                op_param,
                            )
                        )
                    else:
                        # Other lanes: pure wait on the shared interface
                        records.append(
                            _mk_record(
                                rlid,
                                rlane.pc,
                                op,
                                arrival_ns,
                                release_ns,
                                0.0,
                                max(0.0, release_ns - arrival_ns),
                                op_param,
                            )
                        )

                    rlane.pc += 1
                    rlane.t_ns = max(rlane.t_ns, release_ns)
                    rlane.blocked_ccl = None
                    rlane.ccl_seq += 1

                ccl_arrivals[seq] = {}

            # This lane stays blocked until release
            continue

        # Non-sync ops
        # simplistic memory queue model: increase depth for load/store and decay by 1 when compute happens
        mem_q = s.mem_queue_depth
        lat = model.op_latency_cycles(op, op_param, mem_queue_depth=mem_q)
        core_freq = lane_freq_ghz(lid)
        latency_ns = float(lat.cycles) / core_freq if core_freq > 0 else 0.0
        end_ns = start_ns + latency_ns

        # Update mem queue depth heuristic
        if op in ("load", "store"):
            s.mem_queue_depth += 1
        elif op == "compute":
            s.mem_queue_depth = max(0, s.mem_queue_depth - 1)

        # Commit
        records.append(_mk_record(lid, s.pc, op, start_ns, end_ns, latency_ns, wait_ns, op_param))
        s.pc += 1
        s.t_ns = end_ns

    return records


def _mk_record(
    core_id: int,
    op_index: int,
    op: str,
    start_ns: float,
    end_ns: float,
    latency_ns: float,
    wait_ns: float,
    op_param: Dict[str, int],
) -> Dict[str, object]:
    # Normalize params
    return {
        "core_id": core_id,
        "op_index": op_index,
        "op": op,
        "start_ns": round(start_ns, 6),
        "end_ns": round(end_ns, 6),
        "latency_ns": round(latency_ns, 6),
        "wait_ns": round(wait_ns, 6),
        "in0_size": op_param.get("in0_size", ""),
        "in1_size": op_param.get("in1_size", ""),
        "out_size": op_param.get("out_size", ""),
        "sync_id": op_param.get("sync_id", ""),
    }


def write_csv(path: str, records: List[Dict[str, object]]) -> None:
    fieldnames = [
        "core_id",
        "op_index",
        "op",
        "start_ns",
        "end_ns",
        "latency_ns",
        "wait_ns",
        "in0_size",
        "in1_size",
        "out_size",
        "sync_id",
    ]

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in sorted(records, key=lambda x: (int(x["core_id"]), int(x["op_index"]))):
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="system_config.json",
                    help="Path to system_config.json")
    ap.add_argument("--commands", default="command_stream.json",
                    help="Path to command_stream.json")
    args = ap.parse_args()

    # Derive output CSV name from commands file
    cmd_base = os.path.splitext(os.path.basename(args.commands))[0]
    out_csv = f"{cmd_base}.csv"

    sys_cfg = SysConfig.from_json(args.system)
    programs = load_command_stream(args.commands)

    records = simulate(sys_cfg, programs)
    write_csv(out_csv, records)

    # A tiny summary
    max_end = max((r["end_ns"] for r in records), default=0.0)
    print(f"Wrote {len(records)} records to {out_csv}")
    print(f"Simulated makespan: {max_end} ns")

    out_png = os.path.splitext(out_csv)[0] + ".png"
    sys.argv = [
        "chiplet_behavior_plot.py",
        "--csv", out_csv,
        "--out", out_png,
     #   "--no_show",
    ]
    cbp.run_plot()

if __name__ == "__main__":
    main()
