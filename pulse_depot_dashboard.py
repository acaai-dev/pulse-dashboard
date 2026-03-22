from dataclasses import dataclass
import copy

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import io
from matplotlib.backends.backend_pdf import PdfPages
import json
import zipfile

import time


# =========================
# PULSE WEIGHT DEFAULTS
# =========================


if "weight_risk" not in st.session_state:
    st.session_state["weight_risk"] = 2.2

if "weight_future_pressure" not in st.session_state:
    st.session_state["weight_future_pressure"] = 25.0

if "weight_price_long" not in st.session_state:
    st.session_state["weight_price_long"] = 120.0

if "weight_price_mid" not in st.session_state:
    st.session_state["weight_price_mid"] = 80.0

if "weight_price_short" not in st.session_state:
    st.session_state["weight_price_short"] = 30.0

if "weight_battery_penalty_high" not in st.session_state:
    st.session_state["weight_battery_penalty_high"] = 25.0

if "weight_battery_penalty_mid" not in st.session_state:
    st.session_state["weight_battery_penalty_mid"] = 10.0

if "agent_override_mode" not in st.session_state:
    st.session_state["agent_override_mode"] = "None"   

if "operator_event_log" not in st.session_state:
    st.session_state["operator_event_log"] = []  

if "saved_cases" not in st.session_state:
    st.session_state["saved_cases"] = []       

# ============================================================
# STREAMLIT CONFIG
# ============================================================


st.set_page_config(
    page_title="Pulse Energy Orchestration Dashboard",
    page_icon="⚡",
    layout="wide",
)

if "selected_scenario" not in st.session_state:
    st.session_state.selected_scenario = "Normal Depot"

if "replay_running" not in st.session_state:
    st.session_state.replay_running = False

if "replay_time" not in st.session_state:
    st.session_state.replay_time = 18.0

if "pending_weight_preset" not in st.session_state:
    st.session_state["pending_weight_preset"] = None   

if "run_history" not in st.session_state:
    st.session_state["run_history"] = []      


st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #07111f 0%, #0b1728 100%);
        color: #e8eef9;
    }

    section[data-testid="stSidebar"] {
        background: #08101c;
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    h1, h2, h3, h4, h5, h6, p, label, div, span {
        color: #e8eef9;
    }

    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 16px;
        padding: 14px 16px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.18);
    }

    div[data-testid="stDataFrame"] {
        background: rgba(255,255,255,0.03);
        border-radius: 16px;
        padding: 6px;
        border: 1px solid rgba(255,255,255,0.06);
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    .pulse-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 18px;
        padding: 18px 20px;
        margin-bottom: 12px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.16);
    }

    .pulse-title {
        font-size: 14px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #7fb3ff;
        margin-bottom: 6px;
    }

    .pulse-big {
        font-size: 28px;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 4px;
    }

    .pulse-small {
        font-size: 13px;
        color: #9fb0c8;
    }

    .status-green {
        color: #7CFCB2;
        font-weight: 600;
    }

    .status-amber {
        color: #FFD166;
        font-weight: 600;
    }

    .status-red {
        color: #FF6B6B;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# MODELS
# ============================================================

@dataclass
class Truck:
    name: str
    arrival: float
    departure: float
    energy_needed: float
    max_power: float

    def normalized_departure(self) -> float:
        return self.departure if self.departure >= self.arrival else self.departure + 24

@dataclass
class Charger:
    name: str
    max_power: float
    is_available: bool = True

# ============================================================
# CONSTANTS / DEFAULT DATA
# ============================================================

STEP_HOURS = 0.5

DEFAULT_TRUCKS = [
    Truck("T1", 18.0, 4.0, 300, 150),
    Truck("T2", 18.5, 5.0, 200, 150),
    Truck("T3", 19.0, 6.0, 400, 150),
    Truck("T4", 19.5, 3.0, 150, 150),
    Truck("T5", 20.0, 7.0, 250, 150),
]

DEFAULT_CHARGERS = [
    Charger("C1", 150),
    Charger("C2", 150),
    Charger("C3", 100),
]

SCENARIO_PRESETS = {
    "Normal Depot": {
        "grid_limit_kw": 600,
        "battery_capacity_kwh": 300,
        "battery_initial_soc_kwh": 200,
        "battery_max_discharge_kw": 150,
        "battery_max_charge_kw": 100,
        "trucks": [
            Truck("T1", 18.0, 4.0, 300, 150),
            Truck("T2", 18.5, 5.0, 200, 150),
            Truck("T3", 19.0, 6.0, 400, 150),
            Truck("T4", 19.5, 3.0, 150, 150),
            Truck("T5", 20.0, 7.0, 250, 150),
        ],
    },
    "Grid Constrained Peak": {
        "grid_limit_kw": 400,
        "battery_capacity_kwh": 300,
        "battery_initial_soc_kwh": 200,
        "battery_max_discharge_kw": 150,
        "battery_max_charge_kw": 100,
        "trucks": [
            Truck("T1", 18.0, 4.0, 350, 150),
            Truck("T2", 18.5, 5.0, 300, 150),
            Truck("T3", 19.0, 6.0, 450, 150),
            Truck("T4", 19.5, 3.0, 250, 150),
            Truck("T5", 20.0, 7.0, 300, 150),
        ],
    },
    "Future Scarcity": {
        "grid_limit_kw": 400,
        "battery_capacity_kwh": 250,
        "battery_initial_soc_kwh": 140,
        "battery_max_discharge_kw": 120,
        "battery_max_charge_kw": 100,
        "trucks": [
            Truck("T1", 18.0, 7.0, 250, 150),
            Truck("T2", 18.5, 6.5, 220, 150),
            Truck("T3", 21.0, 2.5, 380, 150),
            Truck("T4", 21.5, 3.0, 300, 150),
            Truck("T5", 22.0, 4.0, 260, 150),
        ],
    },
}
STRESS_PRESETS = {
    "None": {
        "enabled": False,
    },
    "Grid Collapse": {
        "enabled": True,
        "event_time": 21.0,
        "collapsed_grid_limit_kw": 300,
    },
}

# ============================================================
# CORE ENGINE
# ============================================================

def active_trucks(trucks: list[Truck], t: float) -> list[Truck]:
    return [
        tr for tr in trucks
        if tr.arrival <= t < tr.normalized_departure() and tr.energy_needed > 0
    ]


def urgency(truck: Truck, t: float) -> float:
    hours_left = max(truck.normalized_departure() - t, STEP_HOURS)
    return truck.energy_needed / hours_left


def deadline_risk(truck: Truck, t: float) -> float:
    hours_left = max(truck.normalized_departure() - t, STEP_HOURS)
    max_deliverable_kwh = hours_left * truck.max_power
    energy_gap = max(0.0, truck.energy_needed - max_deliverable_kwh)
    return energy_gap


def energy_price_eur_per_kwh(t: float) -> float:
    hour = t if t < 24 else t - 24

    if 18 <= hour < 21:
        return 0.30
    if 21 <= hour < 24:
        return 0.22
    if 0 <= hour < 6:
        return 0.12
    return 0.18


def dispatch_score(
    truck: Truck,
    t: float,
    future_pressure: float,
    energy_price: float,
    battery_soc_kwh: float,
    reserve_target_kwh: float,
    dynamic_weights: dict | None = None,
) -> float:
    urg = urgency(truck, t)
    risk = deadline_risk(truck, t)

    hours_left = max(truck.normalized_departure() - t, STEP_HOURS)

    dynamic_weights = dynamic_weights or {}

    risk_boost = dynamic_weights.get("risk_boost", 1.0)
    future_boost = dynamic_weights.get("future_boost", 1.0)
    battery_penalty_boost = dynamic_weights.get("battery_penalty_boost", 1.0)
    price_penalty_boost = dynamic_weights.get("price_penalty_boost", 1.0)

    battery_penalty = 0.0
    if battery_soc_kwh <= reserve_target_kwh + 10:
        battery_penalty = st.session_state.weight_battery_penalty_high
    elif battery_soc_kwh <= reserve_target_kwh + 30:
        battery_penalty = st.session_state.weight_battery_penalty_mid

    if hours_left > 6:
        price_penalty = energy_price * st.session_state.weight_price_long
    elif hours_left > 3:
        price_penalty = energy_price * st.session_state.weight_price_mid
    else:
        price_penalty = energy_price * st.session_state.weight_price_short

    dynamic_weights = dynamic_weights or {}

    risk_boost = dynamic_weights.get("risk_boost", 1.0)
    future_boost = dynamic_weights.get("future_boost", 1.0)
    battery_penalty_boost = dynamic_weights.get("battery_penalty_boost", 1.0)
    price_penalty_boost = dynamic_weights.get("price_penalty_boost", 1.0)

    score = (
        urg * 1.0
        + risk * st.session_state.weight_risk * risk_boost
        + future_pressure * st.session_state.weight_future_pressure * future_boost
        - price_penalty * price_penalty_boost
        - battery_penalty * battery_penalty_boost
    )

    return max(score, 0.0)

def dispatch_score_components(
    truck: Truck,
    t: float,
    future_pressure: float,
    energy_price: float,
    battery_soc_kwh: float,
    reserve_target_kwh: float,
) -> dict:
    urg = urgency(truck, t)
    risk = deadline_risk(truck, t)
    hours_left = max(truck.normalized_departure() - t, STEP_HOURS)

    if battery_soc_kwh <= reserve_target_kwh + 10:
        battery_penalty = st.session_state["weight_battery_penalty_high"]
    elif battery_soc_kwh <= reserve_target_kwh + 30:
        battery_penalty = st.session_state["weight_battery_penalty_mid"]
    else:
        battery_penalty = 0.0

    if hours_left > 6:
        price_penalty = energy_price * st.session_state["weight_price_long"]
    elif hours_left > 3:
        price_penalty = energy_price * st.session_state["weight_price_mid"]
    else:
        price_penalty = energy_price * st.session_state["weight_price_short"]

    urgency_component = urg * 1.0
    risk_component = risk * st.session_state["weight_risk"] * risk_boost
    future_component = future_pressure * st.session_state["weight_future_pressure"] * future_boost

    adjusted_price_penalty = price_penalty * price_penalty_boost
    adjusted_battery_penalty = battery_penalty * battery_penalty_boost

    final_score = max(
        urgency_component
        + risk_component
        + future_component
        - adjusted_price_penalty
        - adjusted_battery_penalty,
        0.0,
    )

    return {
        "truck": truck.name,
        "urgency_component": round(urgency_component, 2),
        "risk_component": round(risk_component, 2),
        "future_component": round(future_component, 2),
        "price_penalty": round(adjusted_price_penalty, 2),
        "battery_penalty": round(adjusted_battery_penalty, 2),
        "risk_boost": round(risk_boost, 2),
        "future_boost": round(future_boost, 2),
        "battery_penalty_boost": round(battery_penalty_boost, 2),
        "price_penalty_boost": round(price_penalty_boost, 2),
        "dispatch_score": round(final_score, 2),
    }


def allocate_naive(active: list[Truck]) -> dict[str, float]:
    return {tr.name: tr.max_power for tr in active}


def battery_support_needed(total_requested_kw: float, grid_limit_kw: float) -> float:
    return max(0.0, total_requested_kw - grid_limit_kw)

def estimate_future_pressure(
    trucks: list[Truck],
    t: float,
    grid_limit_kw: float,
    horizon_hours: float = 2.0,
) -> float:
    """
    Schat de druk in de komende uren.
    Heel simpel:
    - kijk naar trucks die binnen de horizon actief zullen zijn
    - som hun benodigde gemiddelde laadsnelheid
    - vergelijk met grid limit
    """
    horizon_end = t + horizon_hours
    expected_kw = 0.0

    for tr in trucks:
        dep = tr.normalized_departure()

        # truck is relevant als hij nu of binnen horizon actief is
        if tr.energy_needed <= 0:
            continue

        if tr.arrival < horizon_end and dep > t:
            hours_left = max(dep - t, STEP_HOURS)
            avg_kw_needed = tr.energy_needed / hours_left
            expected_kw += min(tr.max_power, avg_kw_needed)

    if grid_limit_kw <= 0:
        return 0.0

    return round(expected_kw / grid_limit_kw, 2)

def price_eur_per_kwh(t: float) -> float:
    h = int(t) % 24
    if 0 <= h < 6:
        return 0.09
    if 6 <= h < 16:
        return 0.12
    if 16 <= h < 20:
        return 0.30
    return 0.14

def reserve_soc_target_kwh(
    future_pressure: float,
    battery_capacity_kwh: float,
) -> float:
    """
    Bepaal hoeveel batterijreserve Pulse wil bewaren.
    """
    if future_pressure >= 1.4:
        return min(battery_capacity_kwh, 120.0)
    if future_pressure >= 1.1:
        return min(battery_capacity_kwh, 80.0)
    return min(battery_capacity_kwh, 20.0)

def should_skip_truck(
    truck: Truck,
    t: float,
    future_pressure: float,
    mesh_state: dict,
) -> bool:
    hours_left = max(truck.normalized_departure() - t, STEP_HOURS)
    required_kw = truck.energy_needed / hours_left if hours_left > 0 else truck.max_power
    wait_steps = mesh_state.get(truck.name, {}).get("wait_steps", 0)

    price = price_eur_per_kwh(t)

    # 🔒 Bescherm trucks die al wachten
    if wait_steps >= 2:
        return False

    # 🟢 Lage druk → geen skips
    if future_pressure < 0.7:
        return False

    # 🔴 Hoge prijs → liever wachten als niet urgent
    if price > 0.25 and required_kw < 35:
        return True

    # 🔵 Hoge druk → lage urgentie skippen
    if future_pressure > 0.8 and required_kw < 28:
        return True

    return False

def allocate_pulse(
    active: list[Truck],
    all_trucks: list[Truck],
    chargers: list[Charger],
    t: float,
    grid_limit_kw: float,
    battery_soc_kwh: float,
    battery_capacity_kwh: float,
    battery_max_discharge_kw: float,
) -> tuple[dict[str, float], float, float, float, float, dict[str, str]]:
    if not active:
        future_pressure = estimate_future_pressure(all_trucks, t, grid_limit_kw)
        reserve_target = reserve_soc_target_kwh(future_pressure, battery_capacity_kwh)
        return {}, 0.0, battery_soc_kwh, future_pressure, reserve_target, {}

    future_pressure = estimate_future_pressure(all_trucks, t, grid_limit_kw)
    reserve_target = reserve_soc_target_kwh(future_pressure, battery_capacity_kwh)
    energy_price = energy_price_eur_per_kwh(t)

    charger_assignments = assign_chargers_to_trucks(
        active,
        chargers,
        t,
        future_pressure,
        energy_price,
        battery_soc_kwh,
        reserve_target,
    )

    assigned_trucks = [tr for tr in active if tr.name in charger_assignments]

    scores = {
        tr.name: dispatch_score(
            tr,
            t,
            future_pressure,
            energy_price,
            battery_soc_kwh,
            reserve_target,
        )
        for tr in assigned_trucks
    }

    total_score = sum(scores.values())

    if total_score <= 0 and assigned_trucks:
        scores = {tr.name: 1.0 for tr in assigned_trucks}
        total_score = sum(scores.values())

    raw_request = {}
    total_effective_capacity = sum(
        min(trk.max_power, charger_assignments[trk.name].max_power)
        for trk in assigned_trucks
    )

    for tr in assigned_trucks:
        charger = charger_assignments[tr.name]
        effective_max_power = min(tr.max_power, charger.max_power)

        share = scores[tr.name] / total_score if total_score > 0 else 0.0
        proposed_kw = share * total_effective_capacity

        raw_request[tr.name] = min(effective_max_power, proposed_kw)

    total_requested = sum(raw_request.values())

    support_needed_kw = battery_support_needed(total_requested, grid_limit_kw)

    usable_battery_kwh = max(0.0, battery_soc_kwh - reserve_target)
    max_possible_from_soc_kw = usable_battery_kwh / STEP_HOURS

    battery_discharge_kw = min(
        support_needed_kw,
        battery_max_discharge_kw,
        max_possible_from_soc_kw,
    )

    total_available_kw = grid_limit_kw + battery_discharge_kw

    if total_requested <= total_available_kw:
        allocation = {k: round(v, 1) for k, v in raw_request.items()}
    else:
        scale = total_available_kw / total_requested if total_requested > 0 else 0.0
        allocation = {
            name: round(power * scale, 1)
            for name, power in raw_request.items()
        }

    for tr in active:
        if tr.name not in allocation:
            allocation[tr.name] = 0.0

    battery_soc_kwh = max(0.0, battery_soc_kwh - battery_discharge_kw * STEP_HOURS)

    assignment_names = {
        truck_name: charger.name
        for truck_name, charger in charger_assignments.items()
    }

    return (
        allocation,
        round(battery_discharge_kw, 1),
        round(battery_soc_kwh, 1),
        future_pressure,
        reserve_target,
        assignment_names,
    )

def battery_should_charge(
    t: float,
    future_pressure: float,
    battery_soc_kwh: float,
    battery_capacity_kwh: float,
) -> bool:
    price = energy_price_eur_per_kwh(t)
    soc_ratio = battery_soc_kwh / battery_capacity_kwh if battery_capacity_kwh > 0 else 0.0

    if battery_capacity_kwh <= 0:
        return False

    # goedkoop moment + nog plaats in batterij
    if price <= 0.12 and soc_ratio < 0.85 and future_pressure < 0.9:
        return True

    return False

def allocate_mesh(
    active: list[Truck],
    all_trucks: list[Truck],
    chargers: list[Charger],
    t: float,
    grid_limit_kw: float,
    battery_soc_kwh: float,
    battery_capacity_kwh: float,
    battery_max_discharge_kw: float,
    mesh_state: dict,
    agent_decision: dict | None = None,
    agent_weight_profile: dict | None = None,
    iterations: int = 5,
) -> tuple[dict[str, float], float, float, float, float, dict[str, str], dict[str, dict]]:
    if not active:
        future_pressure = estimate_future_pressure(all_trucks, t, grid_limit_kw)
        reserve_target = reserve_soc_target_kwh(future_pressure, battery_capacity_kwh)
        return {}, 0.0, battery_soc_kwh, future_pressure, reserve_target, {}, {}

    agent_decision = agent_decision or {}
    agent_weight_profile = agent_weight_profile or {}

    future_pressure = estimate_future_pressure(all_trucks, t, grid_limit_kw)
    reserve_target = reserve_soc_target_kwh(future_pressure, battery_capacity_kwh)
    energy_price = energy_price_eur_per_kwh(t)

    active_truck_names = [tr.name for tr in active]

    mesh_factor = {
         tr.name: mesh_state.get(tr.name, {}).get("factor", 1.0)
         for tr in active
    }
    if agent_decision is not None:
        action = agent_decision.get("action", "hold")
        target_trucks = set(agent_decision.get("target_trucks", []))
        multiplier = float(agent_decision.get("mesh_factor_multiplier", 1.0))

        if action == "boost_starving_truck":
            for tr in active:
                if tr.name in target_trucks:
                    mesh_factor[tr.name] *= multiplier

        elif action in ["protect_grid", "protect_battery"]:
            for tr in active:
                mesh_factor[tr.name] *= multiplier

    desired_kw = {tr.name: 0.0 for tr in active}
    request_kw = {tr.name: 0.0 for tr in active}
    allocated_kw = {tr.name: 0.0 for tr in active}
    shortage_kw = {tr.name: 0.0 for tr in active}

    final_assignments: dict[str, Charger] = {}
    battery_discharge_kw = 0.0
    skipped_trucks: set[str] = set()

    available_chargers = sorted(
        [c for c in chargers if c.is_available],
        key=lambda c: c.max_power,
        reverse=True,
    )

    for _ in range(iterations):
        # --------------------------------------------------
        # 1) Every active truck computes its desired power
        # --------------------------------------------------
        for tr in active:
            base_score = dispatch_score(
                tr,
                t,
                future_pressure,
                energy_price,
                battery_soc_kwh,
                reserve_target,
                dynamic_weights=agent_weight_profile,
            )

            urg = urgency(tr, t)
            hours_left = max(tr.normalized_departure() - t, STEP_HOURS)
            required_kw = tr.energy_needed / hours_left if hours_left > 0 else tr.max_power

            desired_kw[tr.name] = max(required_kw, urg, base_score) * mesh_factor[tr.name]

        # --------------------------------------------------
        # 2) Assign chargers to trucks with highest pressure
        # --------------------------------------------------
        eligible_active = []
        skipped_trucks.clear()

        for tr in active:
            if should_skip_truck(tr, t, future_pressure, mesh_state):
                skipped_trucks.add(tr.name)
            else:
                eligible_active.append(tr)

        fairness_boost = agent_weight_profile.get("fairness_boost", 1.0)

        ranked_active = sorted(
            eligible_active,
            key=lambda tr: (
                desired_kw[tr.name]
                + 15.0 * fairness_boost * mesh_state.get(tr.name, {}).get("wait_steps", 0)
            ),
            reverse=True,
        )

        charger_assignments: dict[str, Charger] = {}
        for tr, ch in zip(ranked_active, available_chargers):
            charger_assignments[tr.name] = ch

        final_assignments = charger_assignments
        assigned_names = set(charger_assignments.keys())

        for tr in active:
            if tr.name not in assigned_names and desired_kw[tr.name] > 0:
                skipped_trucks.add(tr.name)

        # --------------------------------------------------
        # 3) Convert desired power into requestable power
        # --------------------------------------------------
        for tr in active:
            if tr.name in charger_assignments:
                charger = charger_assignments[tr.name]
                effective_max_power = min(tr.max_power, charger.max_power)
                request_kw[tr.name] = min(desired_kw[tr.name], effective_max_power)
            else:
                request_kw[tr.name] = 0.0

        total_requested = sum(request_kw[name] for name in active_truck_names)

        # --------------------------------------------------
        # 4) Battery support and total available power
        # --------------------------------------------------
        support_needed_kw = battery_support_needed(total_requested, grid_limit_kw)
        usable_battery_kwh = max(0.0, battery_soc_kwh - reserve_target)
        max_possible_from_soc_kw = usable_battery_kwh / STEP_HOURS if STEP_HOURS > 0 else 0.0

        battery_discharge_kw = min(
            support_needed_kw,
            battery_max_discharge_kw,
            max_possible_from_soc_kw,
        )

        total_available_kw = grid_limit_kw + battery_discharge_kw

        # --------------------------------------------------
        # 5) Resolve conflicts proportionally
        # --------------------------------------------------
        if total_requested <= total_available_kw:
            for name in active_truck_names:
                allocated_kw[name] = request_kw[name]
        else:
            for name in active_truck_names:
                share = request_kw[name] / total_requested if total_requested > 0 else 0.0
                allocated_kw[name] = share * total_available_kw

        # --------------------------------------------------
        # 6) Shortage is based on DESIRED power, not request
        # --------------------------------------------------
        for tr in active:
            shortage_kw[tr.name] = max(0.0, desired_kw[tr.name] - allocated_kw[tr.name])

            if shortage_kw[tr.name] > 0:
                pressure_boost = 1.0 + min(shortage_kw[tr.name] / 100.0, 0.20)
                mesh_factor[tr.name] *= pressure_boost
            else:
                mesh_factor[tr.name] *= 0.97

            mesh_factor[tr.name] = max(0.7, min(mesh_factor[tr.name], 3.5))

    # ------------------------------------------------------
    # 7) Final battery SOC update after final allocation
    # ------------------------------------------------------
    total_requested = sum(request_kw[name] for name in active_truck_names)
    support_needed_kw = battery_support_needed(total_requested, grid_limit_kw)
    usable_battery_kwh = max(0.0, battery_soc_kwh - reserve_target)
    max_possible_from_soc_kw = usable_battery_kwh / STEP_HOURS if STEP_HOURS > 0 else 0.0

    battery_discharge_kw = min(
        support_needed_kw,
        battery_max_discharge_kw,
        max_possible_from_soc_kw,
    )

    battery_soc_kwh = max(0.0, battery_soc_kwh - battery_discharge_kw * STEP_HOURS)

    allocation = {name: round(allocated_kw[name], 1) for name in active_truck_names}

    assignment_names = {
        truck_name: charger.name
        for truck_name, charger in final_assignments.items()
    }

    for tr in active:
         name = tr.name
         prev_wait = mesh_state.get(name, {}).get("wait_steps", 0)

         if allocated_kw[name] > 0:
             new_wait = 0
             new_factor = mesh_factor[name] * 0.985
         elif desired_kw[name] > 0:
             new_wait = prev_wait + 1
             starvation_boost = 1.0 + min(0.04 * new_wait, 0.18)
             new_factor = mesh_factor[name] * starvation_boost
         else:
             new_wait = prev_wait
             new_factor = mesh_factor[name] * 0.98

         new_factor = max(0.7, min(new_factor, 3.2))

         mesh_state[name] = {
             "factor": new_factor,
             "wait_steps": int(new_wait),
         }

         mesh_debug = {
             tr.name: {
                 "desired_kw": round(desired_kw[tr.name], 1),
                 "request_kw": round(request_kw[tr.name], 1),
                 "allocated_kw": round(allocated_kw[tr.name], 1),
                 "shortage_kw": round(shortage_kw[tr.name], 1),
                 "mesh_factor": round(mesh_state.get(tr.name, {}).get("factor", mesh_factor[tr.name]), 2),
                 "wait_steps": int(mesh_state.get(tr.name, {}).get("wait_steps", 0)),
                 "skipped": tr.name in skipped_trucks,
                 "agent_action": agent_decision.get("action", "hold"),
                 "risk_boost": agent_weight_profile.get("risk_boost", 1.0),
                 "future_boost": agent_weight_profile.get("future_boost", 1.0),
                 "fairness_boost": agent_weight_profile.get("fairness_boost", 1.0),
             }
             for tr in active
         }

    return (
        allocation,
        round(battery_discharge_kw, 1),
        round(battery_soc_kwh, 1),
        future_pressure,
        reserve_target,
        assignment_names,
        mesh_debug,
    )



def get_latest_truck_rows(result: dict) -> pd.DataFrame:
    df = result["trace_df"]
    return df[
        (df["time"] == df["time"].max()) &
        (df["truck"] != "SITE_TOTAL")
    ].copy()

def get_effective_grid_limit(
    base_grid_limit_kw: float,
    stress_mode: str,
    t: float,
) -> float:
    stress = STRESS_PRESETS.get(stress_mode, {"enabled": False})

    if not stress["enabled"]:
        return base_grid_limit_kw

    if stress_mode == "Grid Collapse" and t >= stress["event_time"]:
        return stress["collapsed_grid_limit_kw"]

    return base_grid_limit_kw


def assign_chargers_to_trucks(
    active: list[Truck],
    chargers: list[Charger],
    t: float,
    future_pressure: float,
    energy_price: float,
    battery_soc_kwh: float,
    reserve_target_kwh: float,
) -> dict[str, Charger]:
    scored_trucks = []

    for tr in active:
        score = dispatch_score(
            tr,
            t,
            future_pressure,
            energy_price,
            battery_soc_kwh,
            reserve_target_kwh,
        )

        urg = urgency(tr, t)

        # Zachtere toegang:
        # truck mag ook meedoen als urgency duidelijk aanwezig is
        if score > 0 or urg >= 10:
            effective_score = max(score, 0.5)
            scored_trucks.append((tr, effective_score))

    scored_trucks.sort(key=lambda x: x[1], reverse=True)

    available_chargers = sorted(
        [c for c in chargers if c.is_available],
        key=lambda c: c.max_power,
        reverse=True,
    )

    assignments: dict[str, Charger] = {}

    for (tr, _), ch in zip(scored_trucks, available_chargers):
        assignments[tr.name] = ch

    return assignments

# ============================================================
# SIMULATION ENGINE
# ============================================================
def detect_alerts(df, system_state):
    alerts = []

    if df["wait_steps"].max() > 2:
        alerts.append(("warning", "Starvation risk (wait_steps > 2)"))

    if df["shortage_kw"].max() > 20:
        alerts.append(("critical", "Severe shortage (>20 kW)"))

    if system_state["battery_soc"] < system_state.get("reserve_target", 0):
        alerts.append(("warning", "Battery below reserve"))

    if system_state["grid_power_kw"] > system_state["grid_limit_kw"]:
        alerts.append(("critical", "Grid overload"))

    return alerts


def recommend_actions(df, system_state):
    actions = []

    if df["wait_steps"].max() > 2:
        actions.append("Resolve starvation (boost waiting trucks)")

    if df["shortage_kw"].sum() > 50:
        actions.append("Increase allocation or reduce concurrency")

    if system_state["battery_soc"] > 0.8:
        actions.append("Use battery to shave peak")

    if system_state["grid_power_kw"] > 0.9 * system_state["grid_limit_kw"]:
        actions.append("Enter scarcity mode")

    return actions

def add_pdf_header_footer(
    fig,
    selected_scenario: str,
    stress_mode: str,
    agent_policy_mode: str,
    page_number: int,
):
    from datetime import datetime
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch

    date_str = datetime.now().strftime("%Y-%m-%d")

    # Accent line top
    fig.add_artist(Line2D(
        [0.015, 0.985], [0.992, 0.992],
        transform=fig.transFigure,
        linewidth=4,
        color="#4F8CFF",
        solid_capstyle="butt",
    ))

    # Secondary separator
    fig.add_artist(Line2D(
        [0.015, 0.985], [0.965, 0.965],
        transform=fig.transFigure,
        linewidth=0.8,
        color="#D9E4F5",
        solid_capstyle="butt",
    ))

    # Mini logo badge
    badge = FancyBboxPatch(
        (0.02, 0.945),   # x, y
        0.055,           # width
        0.025,           # height
        boxstyle="round,pad=0.004,rounding_size=0.004",
        transform=fig.transFigure,
        linewidth=0,
        facecolor="#4F8CFF",
    )
    fig.add_artist(badge)

    fig.text(
        0.0475, 0.957,
        "PULSE",
        ha="center",
        va="center",
        fontsize=8,
        color="white",
        fontweight="bold",
    )

    # Header title next to badge
    fig.text(
        0.085, 0.982,
        "Energy Orchestration",
        ha="left",
        va="top",
        fontsize=10,
        fontweight="bold",
    )

    fig.text(
        0.98, 0.982,
        f"{selected_scenario} | {date_str}",
        ha="right",
        va="top",
        fontsize=9,
    )

    # Footer separator
    fig.add_artist(Line2D(
        [0.015, 0.985], [0.04, 0.04],
        transform=fig.transFigure,
        linewidth=0.8,
        color="#D9E4F5",
        solid_capstyle="butt",
    ))

    # Footer left
    fig.text(
        0.02, 0.015,
        f"Stress: {stress_mode} | Policy: {agent_policy_mode}",
        ha="left",
        va="bottom",
        fontsize=9,
    )

    # Footer right
    fig.text(
        0.98, 0.015,
        f"Page {page_number}",
        ha="right",
        va="bottom",
        fontsize=9,
    )

def build_executive_pdf_bytes(
    selected_scenario: str,
    stress_mode: str,
    grid_limit_kw: float,
    agent_policy_mode: str,
    override_mode: str,
    naive_score: dict,
    pulse_score: dict,
    mesh_score: dict,
    report_card: dict,
    pulse_result: dict,
    mesh_result: dict,
    policy_comparison_df: pd.DataFrame,
):
    pdf_buffer = io.BytesIO()

    with PdfPages(pdf_buffer) as pdf: 
        page_number = 1   
        # ---------------------------
        # PAGE 0 — Cover page
        # ---------------------------
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")

        from matplotlib.patches import FancyBboxPatch

        badge = FancyBboxPatch(
            (0.41, 0.79),
            0.18,
            0.05,
            boxstyle="round,pad=0.01,rounding_size=0.01",
            transform=fig.transFigure,
            linewidth=0,
            facecolor="#4F8CFF",
        )
        fig.add_artist(badge)

        ax.text(
        0.5, 0.815,
        "PULSE",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="white",
        )

        ax.text(
            0.5, 0.72,
            "PULSE ENERGY ORCHESTRATION",
            ha="center",
            va="center",
            fontsize=26,
            fontweight="bold",
        )

        ax.text(
            0.5, 0.60,
            "Executive Scenario Report",
            ha="center",
            va="center",
            fontsize=18,
        )

        ax.text(
            0.5, 0.46,
            f"Scenario: {selected_scenario}",
            ha="center",
            va="center",
            fontsize=14,
        )

        ax.text(
            0.5, 0.40,
            f"Stress Mode: {stress_mode}",
            ha="center",
            va="center",
            fontsize=14,
        )

        ax.text(
            0.5, 0.34,
            f"Policy: {agent_policy_mode} | Override: {override_mode}",
            ha="center",
            va="center",
            fontsize=13,
        )

        ax.text(
            0.5, 0.20,
            "AI-driven depot control for grid, battery, and truck charging orchestration",
            ha="center",
            va="center",
            fontsize=12,
            style="italic",
        )

        add_pdf_header_footer(
            fig,
            selected_scenario,
            stress_mode,
            agent_policy_mode,
            page_number,
        )
        page_number += 1

        add_pdf_header_footer(
            fig,
            selected_scenario,
            stress_mode,
            agent_policy_mode,
            page_number,
        )
        page_number += 1

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # ---------------------------
        # PAGE 1 — Executive summary
        # ---------------------------
        fig, ax = plt.subplots(figsize=(11.69, 8.27))  # A4 landscape
        ax.axis("off")

        peak_reduction = naive_score["peak_power_kw"] - pulse_score["peak_power_kw"]
        cost_reduction = naive_score["energy_cost_eur"] - pulse_score["energy_cost_eur"]

        summary_lines = [
            "Pulse Energy Orchestration — Executive Summary",
            "",
            f"Scenario: {selected_scenario}",
            f"Stress mode: {stress_mode}",
            f"Grid limit: {grid_limit_kw:.0f} kW",
            f"Agent policy: {agent_policy_mode}",
            f"Operator override: {override_mode}",
            "",
            "Core KPIs",
            f"- Naive peak: {naive_score['peak_power_kw']:.1f} kW",
            f"- Pulse peak: {pulse_score['peak_power_kw']:.1f} kW",
            f"- Mesh peak: {mesh_score['peak_power_kw']:.1f} kW",
            f"- Peak reduction vs naive: {peak_reduction:.1f} kW",
            f"- Pulse completion: {pulse_score['completion_rate_pct']:.1f}%",
            f"- Mesh completion: {mesh_score['completion_rate_pct']:.1f}%",
            f"- Pulse cost: €{pulse_score['energy_cost_eur']:.2f}",
            f"- Mesh cost: €{mesh_score['energy_cost_eur']:.2f}",
            f"- Estimated Pulse cost reduction: €{cost_reduction:.2f}",
            "",
            "Report card",
        ]

        for k, v in report_card.items():
            summary_lines.append(f"- {k}: {v}")

        ax.text(
            0.03, 0.97,
            "\n".join(summary_lines),
            va="top",
            ha="left",
            fontsize=11,
            family="monospace",
        )

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # ---------------------------
        # PAGE 2 — Power comparison
        # ---------------------------
        fig = build_pulse_vs_mesh_site_power_chart(
             pulse_result,
             mesh_result,
             grid_limit_kw,
        )
        if fig is not None:
            add_pdf_header_footer(
                  fig,
                 selected_scenario,
                 stress_mode,
                 agent_policy_mode,
                 page_number,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            page_number += 1

        # ---------------------------
        # PAGE 3 — Battery / policy
        # ---------------------------
        battery_fig = build_battery_trader_plot(pulse_result)
        if battery_fig is not None:
            add_pdf_header_footer(
                 battery_fig,
                 selected_scenario,
                 stress_mode,
                 agent_policy_mode,
                 page_number,
            )
            pdf.savefig(battery_fig, bbox_inches="tight")
            plt.close(battery_fig)
            page_number += 1

        # ---------------------------
        # PAGE 4 — Policy comparison
        # ---------------------------
        if not policy_comparison_df.empty:

            if fig is not None:
                add_pdf_header_footer(
                     fig,
                 selected_scenario,
                 stress_mode,
                 agent_policy_mode,
                 page_number,
                )
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_number += 1
            fig = build_policy_comparison_chart(policy_comparison_df, "Peak Power (kW)")
            if fig is not None:
                add_pdf_header_footer(
                     fig,
                     selected_scenario,
                     stress_mode,
                     agent_policy_mode,
                     page_number,
                )
                page_number += 1
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

            fig = build_policy_comparison_chart(policy_comparison_df, "Energy Cost (€)")
            if fig is not None:
                add_pdf_header_footer(
                     fig,
                     selected_scenario,
                     stress_mode,
                     agent_policy_mode,
                     page_number,
                )
                page_number += 1
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

            fig = build_policy_comparison_chart(policy_comparison_df, "Completion Rate (%)")
            if fig is not None:
                add_pdf_header_footer(
                     fig,
                     selected_scenario,
                     stress_mode,
                     agent_policy_mode,
                     page_number,
                )
                page_number += 1

                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

        # ---------------------------
        # FINAL PAGE — Conclusion
        # ---------------------------
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")

        peak_reduction = naive_score["peak_power_kw"] - pulse_score["peak_power_kw"]
        cost_reduction = naive_score["energy_cost_eur"] - pulse_score["energy_cost_eur"]

        if pulse_score["missed_trucks"] == 0 and pulse_score["overload_steps"] == 0:
            verdict = "Strong operational outcome"
            recommendation = (
                "Pulse handled the scenario effectively. "
                "This configuration is suitable for pilot demonstration and stakeholder review."
            )
        elif peak_reduction > 0 or pulse_score["completion_rate_pct"] >= naive_score["completion_rate_pct"]:
            verdict = "Improved but still constrained"
            recommendation = (
                "Pulse improves system behaviour, but the scenario still shows structural constraints. "
                "Recommended next step: tune policy mode, fairness logic, and battery reserve strategy."
            )
        else:
            verdict = "Limited benefit in current setup"
            recommendation = (
                "Current settings do not yet unlock strong performance gains. "
                "Recommended next step: revisit policy, override strategy, and charger allocation logic."
            )

        lines = [
            "Conclusion & Recommendation",
            "",
            f"Verdict: {verdict}",
            "",
            f"- Peak reduction vs naive: {peak_reduction:.1f} kW",
            f"- Pulse completion rate: {pulse_score['completion_rate_pct']:.1f}%",
            f"- Mesh completion rate: {mesh_score['completion_rate_pct']:.1f}%",
            f"- Estimated Pulse cost reduction: €{cost_reduction:.2f}",
            f"- Pulse missed trucks: {pulse_score['missed_trucks']}",
            f"- Mesh missed trucks: {mesh_score['missed_trucks']}",
            "",
            "Recommendation",
            recommendation,
            "",
            "Suggested next analysis",
            "- Compare policy modes under the same scenario",
            "- Test battery-protection and fairness toggles",
            "- Review truck-level reasoning and starvation events",
            "- Export scenario package for stakeholder discussion",
        ]

        ax.text(
            0.05, 0.95,
            "\n".join(lines),
            ha="left",
            va="top",
            fontsize=13,
        )

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()

def build_scenario_export_package(
    selected_scenario: str,
    stress_mode: str,
    grid_limit_kw: float,
    agent_policy_mode: str,
    naive_score: dict,
    pulse_score: dict,
    mesh_score: dict,
    pulse_battery_summary: dict,
    mesh_battery_summary: dict,
    report_card: dict,
    timeline_df: pd.DataFrame,
    policy_comparison_df: pd.DataFrame,
    naive_result: dict,
    pulse_result: dict,
    mesh_result: dict,
    operator_event_log: list,
    saved_cases: list,
) -> bytes:
    summary_payload = {
        "scenario": selected_scenario,
        "stress_mode": stress_mode,
        "grid_limit_kw": grid_limit_kw,
        "agent_policy_mode": agent_policy_mode,
        "naive_score": naive_score,
        "pulse_score": pulse_score,
        "mesh_score": mesh_score,
        "pulse_battery_summary": pulse_battery_summary,
        "mesh_battery_summary": mesh_battery_summary,
        "report_card": report_card,
    }

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary/scenario_summary.json", json.dumps(summary_payload, indent=2))
        zf.writestr("summary/report_card.json", json.dumps(report_card, indent=2))

        zf.writestr(
            "tables/event_timeline.csv",
            timeline_df.to_csv(index=False) if not timeline_df.empty else ""
        )

        zf.writestr(
            "tables/policy_comparison.csv",
            policy_comparison_df.to_csv(index=False) if not policy_comparison_df.empty else ""
        )

        zf.writestr(
            "traces/naive_trace.csv",
            naive_result["trace_df"].to_csv(index=False)
        )
        zf.writestr(
            "traces/pulse_trace.csv",
            pulse_result["trace_df"].to_csv(index=False)
        )
        zf.writestr(
            "traces/mesh_trace.csv",
            mesh_result["trace_df"].to_csv(index=False)
        )

        operator_event_log_df = pd.DataFrame(operator_event_log) if operator_event_log else pd.DataFrame()
        zf.writestr(
            "operator/operator_event_log.csv",
            operator_event_log_df.to_csv(index=False) if not operator_event_log_df.empty else ""
        )

        saved_cases_df = pd.DataFrame([
            {
                "case_name": c.get("case_name", ""),
                "saved_at": c.get("saved_at", ""),
                "selected_scenario": c.get("selected_scenario", ""),
                "stress_mode": c.get("stress_mode", ""),
                "agent_policy_mode": c.get("agent_policy_mode", ""),
                "agent_override_mode": c.get("agent_override_mode", ""),
                "grid_limit_kw": c.get("grid_limit_kw", ""),
            }
            for c in saved_cases
        ]) if saved_cases else pd.DataFrame()

        zf.writestr(
            "cases/saved_cases_summary.csv",
            saved_cases_df.to_csv(index=False) if not saved_cases_df.empty else ""
        )

        zf.writestr(
            "cases/saved_cases_full.json",
            json.dumps(saved_cases, indent=2)
        )

    zip_buffer.seek(0)
    return zip_buffer.getvalue()

def build_case_battery_comparison_chart(result_a: dict, result_b: dict, label_a: str, label_b: str):
    times_a = [t if t < 24 else t - 24 for t in result_a["times"]]
    times_b = [t if t < 24 else t - 24 for t in result_b["times"]]

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(times_a, result_a["battery_soc_trace"], label=f"{label_a} — Battery SOC", linewidth=2)
    ax.plot(times_b, result_b["battery_soc_trace"], label=f"{label_b} — Battery SOC", linewidth=2, linestyle="--")

    ax.set_title("Case Comparison — Battery SOC")
    ax.set_xlabel("Hour")
    ax.set_ylabel("SOC (kWh)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.10)
    return fig

def build_operator_recommendation(
    agent_state: dict,
    agent_decision: dict,
    agent_weight_profile: dict,
) -> dict:
    alerts = agent_state.get("alerts", [])
    starving_trucks = agent_state.get("starving_trucks", [])
    scarcity = float(agent_state.get("scarcity", 0.0) or 0.0)
    battery_soc = float(agent_state.get("battery_soc", 0.0) or 0.0)
    reserve_target = float(agent_state.get("reserve_target", 0.0) or 0.0)
    action = agent_decision.get("action", "hold")
    override_mode = st.session_state.get("agent_override_mode", "None")

    if override_mode != "None":
        return {
            "level": "info",
            "title": "Operator override active",
            "message": f"The system is currently running under manual override: {override_mode}.",
        }

    if starving_trucks and scarcity >= 1.0:
        return {
            "level": "warning",
            "title": "Operator attention advised",
            "message": (
                f"Starvation detected for {', '.join(starving_trucks)} under scarcity "
                f"({scarcity:.2f}). Consider switching to Deadline First or enabling stronger fairness."
            ),
        }

    if battery_soc <= reserve_target + 5:
        return {
            "level": "warning",
            "title": "Battery reserve critical",
            "message": (
                f"Battery SOC ({battery_soc:.1f} kWh) is near reserve target "
                f"({reserve_target:.1f} kWh). Consider Conservative or Battery Saver mode."
            ),
        }

    if action == "reduce_price_exposure":
        return {
            "level": "info",
            "title": "Economic optimisation active",
            "message": "The agent is reducing price exposure. No intervention is needed unless deadlines start slipping.",
        }

    if action == "hold" and not alerts:
        return {
            "level": "success",
            "title": "System stable",
            "message": "The agent sees no strong reason to intervene. Current policy and toggles are behaving as expected.",
        }

    return {
        "level": "info",
        "title": "Monitor current run",
        "message": "The system is operating normally. Keep watching scarcity, battery reserve, and starvation trends.",
    }

def build_policy_comparison_chart(policy_df: pd.DataFrame, metric: str):
    if policy_df.empty or metric not in policy_df.columns:
        return None

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(policy_df["Policy"], policy_df[metric])

    ax.set_title(f"Policy Comparison — {metric}")
    ax.set_xlabel("Policy")
    ax.set_ylabel(metric)
    ax.grid(axis="y", alpha=0.25)

    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.10)
    return fig

def build_agent_action_changes_df(agent_timeline_df: pd.DataFrame) -> pd.DataFrame:
    if agent_timeline_df.empty:
        return pd.DataFrame()

    df = agent_timeline_df.copy()
    df["prev_action"] = df["agent_action"].shift(1)
    changes = df[df["agent_action"] != df["prev_action"]].copy()

    return changes[[
        "time",
        "agent_action",
        "agent_label",
        "agent_alerts",
        "starving_trucks",
        "future_pressure",
        "battery_soc_kwh",
    ]].reset_index(drop=True)


def build_agent_state(latest_df: pd.DataFrame, system_state: dict) -> dict:
    alerts = []

    grid_power = float(system_state.get("grid_power_kw", 0.0))
    grid_limit = float(system_state.get("grid_limit_kw", 1.0))
    battery_soc = float(system_state.get("battery_soc", 0.0))
    reserve_target = float(system_state.get("reserve_target", 0.0))

    scarcity = grid_power / grid_limit if grid_limit > 0 else 0.0

    if scarcity >= 0.95:
        alerts.append("grid_near_limit")
    if battery_soc <= reserve_target + 0.05:
        alerts.append("battery_low")

    starving = []
    if latest_df is not None and not latest_df.empty:
        for _, row in latest_df.iterrows():
            wait_steps = float(row.get("wait_steps", 0) or 0)
            shortage_kw = float(row.get("shortage_kw", 0) or 0)
            if wait_steps >= 2 or shortage_kw >= 25:
                starving.append(str(row["truck"]))

    if starving:
        alerts.append("truck_starvation")

    return {
        "alerts": alerts,
        "scarcity": round(scarcity, 2),
        "battery_soc": battery_soc,
        "reserve_target": reserve_target,
        "starving_trucks": starving,
        "active_trucks": system_state.get("active_trucks", []),
    }


def decide_agent_action(agent_state: dict) -> dict:
    alerts = set(agent_state.get("alerts", []))
    starving_trucks = agent_state.get("starving_trucks", [])

    if "truck_starvation" in alerts and starving_trucks:
        return {
            "action": "boost_starving_truck",
            "target_trucks": starving_trucks,
            "mesh_factor_multiplier": 1.25,
            "label": f"Boost starving trucks: {', '.join(starving_trucks)}",
        }

    if "grid_near_limit" in alerts:
        return {
            "action": "protect_grid",
            "target_trucks": [],
            "mesh_factor_multiplier": 0.95,
            "label": "Protect grid stability",
        }

    if "battery_low" in alerts:
        return {
            "action": "protect_battery",
            "target_trucks": [],
            "mesh_factor_multiplier": 0.95,
            "label": "Conserve battery reserve",
        }

    return {
        "action": "hold",
        "target_trucks": [],
        "mesh_factor_multiplier": 1.0,
        "label": "Hold current strategy",
    }

def get_agent_override_config() -> dict:
    override_mode = st.session_state.get("agent_override_mode", "None")

    return {
        "mode": override_mode,
        "force_deadline": override_mode == "Force Deadline Mode",
        "protect_battery": override_mode == "Protect Battery Now",
        "boost_fairness": override_mode == "Boost Fairness",
        "economic_mode": override_mode == "Economic Mode",
    }

def get_agent_toggle_config() -> dict:
    return {
        "fairness_active": st.session_state.get("toggle_fairness_active", True),
        "battery_protection_active": st.session_state.get("toggle_battery_protection_active", True),
        "price_sensitivity_active": st.session_state.get("toggle_price_sensitivity_active", True),
        "deadline_rescue_active": st.session_state.get("toggle_deadline_rescue_active", True),
    }

def get_agent_policy_config(policy_mode: str) -> dict:
    configs = {
        "Balanced": {
            "risk_bias": 1.00,
            "future_bias": 1.00,
            "battery_bias": 1.00,
            "price_bias": 1.00,
            "fairness_bias": 1.00,
        },
        "Conservative": {
            "risk_bias": 0.95,
            "future_bias": 1.10,
            "battery_bias": 1.25,
            "price_bias": 1.10,
            "fairness_bias": 0.95,
        },
        "Throughput Max": {
            "risk_bias": 1.20,
            "future_bias": 0.95,
            "battery_bias": 0.80,
            "price_bias": 0.85,
            "fairness_bias": 0.90,
        },
        "Battery Saver": {
            "risk_bias": 0.95,
            "future_bias": 1.15,
            "battery_bias": 1.40,
            "price_bias": 1.00,
            "fairness_bias": 0.95,
        },
        "Deadline First": {
            "risk_bias": 1.35,
            "future_bias": 1.10,
            "battery_bias": 0.95,
            "price_bias": 0.90,
            "fairness_bias": 1.00,
        },
    }

    return configs.get(policy_mode, configs["Balanced"])

def build_agent_weight_profile(
    agent_state: dict,
    agent_decision: dict,
    policy_mode: str = "Balanced",
    toggle_config: dict | None = None,
    override_config: dict | None = None,
) -> dict:
    scarcity = float(agent_state.get("scarcity", 0.0) or 0.0)
    starving_count = len(agent_state.get("starving_trucks", []))
    battery_soc = float(agent_state.get("battery_soc", 0.0) or 0.0)
    reserve_target = float(agent_state.get("reserve_target", 0.0) or 0.0)
    action = agent_decision.get("action", "hold")

    toggle_config = toggle_config or {
        "fairness_active": True,
        "battery_protection_active": True,
        "price_sensitivity_active": True,
        "deadline_rescue_active": True,
    }

    override_config = override_config or {
        "mode": "None",
        "force_deadline": False,
        "protect_battery": False,
        "boost_fairness": False,
        "economic_mode": False,
    }

    risk_boost = 1.0
    future_boost = 1.0
    battery_penalty_boost = 1.0
    price_penalty_boost = 1.0
    fairness_boost = 1.0

    if scarcity >= 0.9:
        risk_boost += 0.20
        future_boost += 0.15

    if scarcity >= 1.1:
        risk_boost += 0.25
        future_boost += 0.20
        fairness_boost += 0.15

    if toggle_config.get("battery_protection_active", True):
        if battery_soc <= reserve_target + 20:
            battery_penalty_boost += 0.35

        if battery_soc <= reserve_target + 5:
            battery_penalty_boost += 0.35
            future_boost += 0.15

    if toggle_config.get("fairness_active", True):
        if starving_count >= 1:
            fairness_boost += 0.25

        if starving_count >= 2:
            fairness_boost += 0.25
            risk_boost += 0.10

    if action == "protect_battery":
        battery_penalty_boost += 0.40
        future_boost += 0.10

    elif action == "reduce_price_exposure" and toggle_config.get("price_sensitivity_active", True):
        price_penalty_boost += 0.35

    elif action == "rescue_starving_trucks" and toggle_config.get("deadline_rescue_active", True):
        fairness_boost += 0.40
        risk_boost += 0.10

    elif action == "push_completion" and toggle_config.get("deadline_rescue_active", True):
        risk_boost += 0.35
        future_boost += 0.10

    if override_config.get("force_deadline", False):
        risk_boost += 0.60
        future_boost += 0.15

    if override_config.get("protect_battery", False):
        battery_penalty_boost += 0.70
        future_boost += 0.10

    if override_config.get("boost_fairness", False):
        fairness_boost += 0.60
        risk_boost += 0.10

    if override_config.get("economic_mode", False):
        price_penalty_boost += 0.60

    policy = get_agent_policy_config(policy_mode)    

    risk_boost *= policy["risk_bias"]
    future_boost *= policy["future_bias"]
    battery_penalty_boost *= policy["battery_bias"]
    price_penalty_boost *= policy["price_bias"]
    fairness_boost *= policy["fairness_bias"]

    return {
        "risk_boost": round(risk_boost, 2),
        "future_boost": round(future_boost, 2),
        "battery_penalty_boost": round(battery_penalty_boost, 2),
        "price_penalty_boost": round(price_penalty_boost, 2),
        "fairness_boost": round(fairness_boost, 2),
        "policy_mode": policy_mode,
        "override_mode": override_config.get("mode", "None"),
    }

def simulate(
    trucks: list[Truck],
    mode: str,
    grid_limit_kw: float,
    battery_capacity_kwh: float = 0.0,
    battery_initial_soc_kwh: float = 0.0,
    battery_max_discharge_kw: float = 0.0,
    battery_max_charge_kw: float = 0.0,
    stress_mode: str = "None",
    agent_policy_mode: str = "Balanced",
) -> dict:
    t = 18.0
    times = []
    site_power = []
    grid_power = []
    battery_power = []
    battery_soc_trace = []
    missed = []
    trace_rows = []

    chargers = copy.deepcopy(DEFAULT_CHARGERS)
    battery_soc_kwh = min(battery_initial_soc_kwh, battery_capacity_kwh)

    mesh_state = {
        tr.name: {
            "factor": 1.0,
            "wait_steps": 0,
        }
        for tr in trucks
    }

    agent_decision = {
        "action": "hold",
        "target_trucks": [],
        "mesh_factor_multiplier": 1.0,
        "label": "No agent decision available",
    }

    agent_weight_profile = {
        "risk_boost": 1.0,
        "future_boost": 1.0,
        "battery_penalty_boost": 1.0,
        "price_penalty_boost": 1.0,
        "fairness_boost": 1.0,
    }

    while t < 31.0:
        active = active_trucks(trucks, t)
        mesh_debug = {}

        effective_grid_limit_kw = get_effective_grid_limit(
            grid_limit_kw,
            stress_mode,
            t,
        )

        if mode == "naive":
            allocation = allocate_naive(active)
            total_alloc = sum(allocation.values())
            used_battery_kw = 0.0
            future_pressure = estimate_future_pressure(trucks, t, effective_grid_limit_kw)
            reserve_target = 0.0
            charger_assignments = {}

        elif mode == "pulse":
            allocation, used_battery_kw, battery_soc_kwh, future_pressure, reserve_target, charger_assignments = allocate_pulse(
                active,
                trucks,
                chargers,
                t,
                effective_grid_limit_kw,
                battery_soc_kwh,
                battery_capacity_kwh,
                battery_max_discharge_kw,
            )
            total_alloc = sum(allocation.values())

        elif mode == "mesh":
            latest_rows = trace_rows[-20:] if trace_rows else []
            latest_df = pd.DataFrame(latest_rows)

            if not latest_df.empty and "truck" in latest_df.columns:
                latest_df = latest_df[latest_df["truck"] != "SITE_TOTAL"].copy()
            else:
                latest_df = pd.DataFrame()

            system_state = {
                "grid_power_kw": grid_power[-1] if grid_power else 0.0,
                "grid_limit_kw": effective_grid_limit_kw,
                "battery_soc": battery_soc_kwh,
                "reserve_target": reserve_soc_target_kwh(
                    estimate_future_pressure(trucks, t, effective_grid_limit_kw),
                    battery_capacity_kwh,
                ),
                "active_trucks": [tr.name for tr in active],
            }

            agent_state = build_agent_state(latest_df, system_state)
            agent_decision = decide_agent_action(agent_state)
            agent_weight_profile = build_agent_weight_profile(
                 agent_state,
                 agent_decision,
                 policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
                 toggle_config=get_agent_toggle_config(),
                 override_config=get_agent_override_config(),
            )
        

            allocation, used_battery_kw, battery_soc_kwh, future_pressure, reserve_target, charger_assignments, mesh_debug = allocate_mesh(
                active,
                trucks,
                chargers,
                t,
                effective_grid_limit_kw,
                battery_soc_kwh,
                battery_capacity_kwh,
                battery_max_discharge_kw,
                mesh_state,
                agent_decision=agent_decision,
                agent_weight_profile=agent_weight_profile,
            )
            total_alloc = sum(allocation.values())

        else:
            raise ValueError("mode must be 'naive', 'pulse' or 'mesh'")

        used_grid_kw = min(total_alloc, effective_grid_limit_kw)
        price = energy_price_eur_per_kwh(t)

        battery_charge_kw = 0.0

        if battery_should_charge(
            t,
            future_pressure,
            battery_soc_kwh,
            battery_capacity_kwh,
        ):
            free_grid_kw = max(0.0, effective_grid_limit_kw - used_grid_kw)
            battery_room_kwh = max(0.0, battery_capacity_kwh - battery_soc_kwh)
            max_charge_from_room_kw = battery_room_kwh / STEP_HOURS if STEP_HOURS > 0 else 0.0

            battery_charge_kw = min(
                battery_max_charge_kw,
                free_grid_kw,
                max_charge_from_room_kw,
            )

            battery_soc_kwh = min(
                battery_capacity_kwh,
                battery_soc_kwh + battery_charge_kw * STEP_HOURS,
            )

            used_grid_kw += battery_charge_kw

        active_names = []

        for tr in active:
            alloc_kw = allocation.get(tr.name, 0.0)
            active_names.append(tr.name)

            trace_rows.append({
                "time": round(t if t < 24 else t - 24, 1),
                "truck": tr.name,
                "allocated_kw": alloc_kw,
                "grid_power_kw": None,
                "remaining_kwh_after_step": max(tr.energy_needed - alloc_kw * STEP_HOURS, 0.0),
                "urgency": round(urgency(tr, t), 1),
                "deadline_risk": round(deadline_risk(tr, t), 1),
                "battery_discharge_kw": used_battery_kw,
                "battery_soc_kwh": battery_soc_kwh,
                "energy_price_eur_per_kwh": price,
                "active_trucks": None,
                "future_pressure": future_pressure,
                "reserve_target_kwh": reserve_target,
                "effective_grid_limit_kw": effective_grid_limit_kw,
                "stress_mode": stress_mode,
                "allocation_mode": mode,
                "assigned_charger": charger_assignments.get(tr.name) if mode in ["pulse", "mesh"] else None,
                "dispatch_score": round(
                    dispatch_score(
                        tr,
                        t,
                        future_pressure,
                        price,
                        battery_soc_kwh,
                        reserve_target,
                    ),
                    2,
                ) if mode in ["pulse", "mesh"] else None,
                "desired_kw": mesh_debug.get(tr.name, {}).get("desired_kw") if mode == "mesh" else None,
                "requested_kw": mesh_debug.get(tr.name, {}).get("request_kw") if mode == "mesh" else None,
                "shortage_kw": mesh_debug.get(tr.name, {}).get("shortage_kw") if mode == "mesh" else None,
                "mesh_factor": mesh_debug.get(tr.name, {}).get("mesh_factor") if mode == "mesh" else None,
                "wait_steps": mesh_debug.get(tr.name, {}).get("wait_steps") if mode == "mesh" else None,
                "skipped": mesh_debug.get(tr.name, {}).get("skipped") if mode == "mesh" else None,
                "battery_charge_kw": 0.0,
                "agent_action": agent_decision.get("action", "hold") if mode == "mesh" else None,
                "agent_label": agent_decision.get("label", "") if mode == "mesh" else None,
                "risk_boost": agent_weight_profile.get("risk_boost", 1.0) if mode == "mesh" else 1.0,
                "future_boost": agent_weight_profile.get("future_boost", 1.0) if mode == "mesh" else 1.0,
                "battery_penalty_boost": agent_weight_profile.get("battery_penalty_boost", 1.0) if mode == "mesh" else 1.0,
                "price_penalty_boost": agent_weight_profile.get("price_penalty_boost", 1.0) if mode == "mesh" else 1.0,
                "fairness_boost": agent_weight_profile.get("fairness_boost", 1.0) if mode == "mesh" else 1.0,
                "agent_alerts": ", ".join(agent_state.get("alerts", [])) if mode == "mesh" else "",
                "starving_trucks": ", ".join(agent_state.get("starving_trucks", [])) if mode == "mesh" else "",
                "operator_override_mode": st.session_state.get("agent_override_mode", "None") if mode == "mesh" else "None",
                "operator_override_active": st.session_state.get("agent_override_mode", "None") != "None" if mode == "mesh" else False,  
                
            })

            tr.energy_needed = max(tr.energy_needed - alloc_kw * STEP_HOURS, 0.0)

        trace_rows.append({
            "time": round(t if t < 24 else t - 24, 1),
            "truck": "SITE_TOTAL",
            "allocated_kw": total_alloc,
            "grid_power_kw": used_grid_kw,
            "remaining_kwh_after_step": None,
            "urgency": None,
            "deadline_risk": None,
            "battery_discharge_kw": used_battery_kw,
            "battery_soc_kwh": battery_soc_kwh,
            "energy_price_eur_per_kwh": price,
            "active_trucks": ", ".join(active_names),
            "future_pressure": future_pressure,
            "reserve_target_kwh": reserve_target,
            "effective_grid_limit_kw": effective_grid_limit_kw,
            "stress_mode": stress_mode,
            "allocation_mode": mode,
            "assigned_charger": None,
            "dispatch_score": None,
            "desired_kw": None,
            "requested_kw": None,
            "shortage_kw": None,
            "mesh_factor": None,
            "wait_steps": None,
            "skipped": None,
            "battery_charge_kw": battery_charge_kw,
            "operator_override_mode": st.session_state.get("agent_override_mode", "None") if mode == "mesh" else "None",
            "operator_override_active": st.session_state.get("agent_override_mode", "None") != "None" if mode == "mesh" else False,
        })

        times.append(t)
        site_power.append(total_alloc)
        grid_power.append(used_grid_kw)
        battery_power.append(used_battery_kw)
        battery_soc_trace.append(battery_soc_kwh)

        t += STEP_HOURS

    for tr in trucks:
        if tr.energy_needed > 0:
            missed.append((tr.name, round(tr.energy_needed, 1)))

    return {
        "times": times,
        "site_power": site_power,
        "grid_power": grid_power,
        "battery_power": battery_power,
        "battery_soc_trace": battery_soc_trace,
        "missed": missed,
        "final_trucks": trucks,
        "trace_df": pd.DataFrame(trace_rows),
    }


def compute_energy_cost(result: dict) -> float:
    total_cost = 0.0
    trace_df = result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"]

    for _, row in site_rows.iterrows():
        grid_kw = row["grid_power_kw"]
        price = row["energy_price_eur_per_kwh"]
        energy_kwh = grid_kw * STEP_HOURS
        total_cost += energy_kwh * price

    return round(total_cost, 2)

def build_agent_timeline_df(mesh_result: dict) -> pd.DataFrame:
    trace_df = mesh_result["trace_df"].copy()

    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"].copy()
    if site_rows.empty:
        return pd.DataFrame()

    site_rows = (
        site_rows.sort_values("time")
        .groupby("time", as_index=False)
        .last()
    )

    cols = [
        "time",
        "agent_action",
        "agent_label",
        "agent_alerts",
        "starving_trucks",
        "future_pressure",
        "reserve_target_kwh",
        "battery_soc_kwh",
        "grid_power_kw",
        "effective_grid_limit_kw",
        "risk_boost",
        "future_boost",
        "battery_penalty_boost",
        "price_penalty_boost",
        "fairness_boost",
    ]

    for col in cols:
        if col not in site_rows.columns:
            site_rows[col] = None

    return site_rows[cols].copy()

def build_battery_summary(result: dict) -> dict:
    trace_df = result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"].copy()

    if site_rows.empty:
        return {
            "total_charge_kwh": 0.0,
            "total_discharge_kwh": 0.0,
            "charge_events": 0,
            "discharge_events": 0,
            "final_soc_kwh": 0.0,
        }

    total_charge_kwh = 0.0
    total_discharge_kwh = 0.0
    charge_events = 0
    discharge_events = 0

    for _, row in site_rows.iterrows():
        charge_kw = row.get("battery_charge_kw", 0.0) or 0.0
        discharge_kw = row.get("battery_discharge_kw", 0.0) or 0.0

        if charge_kw > 0:
            total_charge_kwh += charge_kw * STEP_HOURS
            charge_events += 1

        if discharge_kw > 0:
            total_discharge_kwh += discharge_kw * STEP_HOURS
            discharge_events += 1

    final_soc_kwh = site_rows.iloc[-1].get("battery_soc_kwh", 0.0) or 0.0

    return {
        "total_charge_kwh": round(total_charge_kwh, 1),
        "total_discharge_kwh": round(total_discharge_kwh, 1),
        "charge_events": int(charge_events),
        "discharge_events": int(discharge_events),
        "final_soc_kwh": round(final_soc_kwh, 1),
    }

def build_system_verdict(
    naive_score: dict,
    pulse_score: dict,
    mesh_score: dict,
    pulse_battery_summary: dict,
    mesh_battery_summary: dict,
) -> dict:
    return {
        "pulse_peak_gain_kw": round(naive_score["peak_power_kw"] - pulse_score["peak_power_kw"], 1),
        "mesh_peak_gain_kw": round(naive_score["peak_power_kw"] - mesh_score["peak_power_kw"], 1),
        "pulse_completion_gain": round(pulse_score["completion_rate_pct"] - naive_score["completion_rate_pct"], 1),
        "mesh_completion_gain": round(mesh_score["completion_rate_pct"] - naive_score["completion_rate_pct"], 1),
        "pulse_cost_gain_eur": round(naive_score["energy_cost_eur"] - pulse_score["energy_cost_eur"], 2),
        "mesh_cost_gain_eur": round(naive_score["energy_cost_eur"] - mesh_score["energy_cost_eur"], 2),
        "pulse_battery_shift_kwh": round(
            pulse_battery_summary["total_charge_kwh"] + pulse_battery_summary["total_discharge_kwh"], 1
        ),
        "mesh_battery_shift_kwh": round(
            mesh_battery_summary["total_charge_kwh"] + mesh_battery_summary["total_discharge_kwh"], 1
        ),
    }


def build_scorecard(result: dict, grid_limit_kw: float) -> dict:
    peak_power = max(result["site_power"]) if result["site_power"] else 0.0
    overload_steps = sum(1 for p in result["site_power"] if p > grid_limit_kw)

    missed_trucks = len(result["missed"])
    total_trucks = len(result["final_trucks"])
    completed_trucks = total_trucks - missed_trucks

    total_remaining_kwh = round(
        sum(tr.energy_needed for tr in result["final_trucks"]), 1
    )

    completion_rate = round(
        (completed_trucks / total_trucks) * 100, 1
    ) if total_trucks else 0.0

    energy_cost_eur = compute_energy_cost(result)

    # 🔥 BELANGRIJK: energie geleverd berekenen uit trace
    trace_df = result["trace_df"]
    truck_rows = trace_df[trace_df["truck"] != "SITE_TOTAL"]

    if not truck_rows.empty:
        energy_delivered_kwh = round(
            truck_rows["allocated_kw"].fillna(0).sum() * STEP_HOURS, 1
        )
    else:
        energy_delivered_kwh = 0.0

    # 🔋 batterij gebruik
    if result["battery_power"]:
        battery_used_kwh = round(
            sum(result["battery_power"]) * STEP_HOURS, 1
        )
    else:
        battery_used_kwh = 0.0

    return {
        "peak_power_kw": round(peak_power, 1),
        "overload_steps": overload_steps,
        "missed_trucks": missed_trucks,
        "completed_trucks": completed_trucks,
        "completion_rate_pct": completion_rate,
        "remaining_energy_kwh": total_remaining_kwh,
        "energy_cost_eur": energy_cost_eur,
        "energy_delivered_kwh": energy_delivered_kwh,  # 🔥 dit fixe je error
        "battery_used_kwh": battery_used_kwh,
    }
def build_battery_trader_plot(result: dict):
    trace_df = result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"].copy()

    if site_rows.empty:
        return None

    site_rows = (
        site_rows.sort_values("time")
        .groupby("time", as_index=False)
        .last()
    )

    times = site_rows["time"].tolist()
    times = [t if t < 24 else t - 24 for t in times]

    charge_kw = site_rows["battery_charge_kw"].fillna(0).tolist() if "battery_charge_kw" in site_rows.columns else [0] * len(times)
    discharge_kw = site_rows["battery_discharge_kw"].fillna(0).tolist()
    soc_kwh = site_rows["battery_soc_kwh"].fillna(0).tolist()

    fig, ax1 = plt.subplots(figsize=(10, 4))

    ax1.plot(times, charge_kw, label="Battery Charge kW", linewidth=2, linestyle="--")
    ax1.plot(times, discharge_kw, label="Battery Discharge kW", linewidth=2)
    ax1.set_xlabel("Hour")
    ax1.set_ylabel("Charge / Discharge (kW)")
    ax1.set_title("Battery Trader Activity")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(times, soc_kwh, label="Battery SOC (kWh)", linewidth=2, linestyle=":")
    ax2.set_ylabel("SOC (kWh)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.10)
    return fig

def build_pulse_vs_mesh_site_power_chart(
    pulse_result: dict,
    mesh_result: dict,
    grid_limit_kw: float,
):
    pulse_hours = [t if t < 24 else t - 24 for t in pulse_result["times"]]
    mesh_hours = [t if t < 24 else t - 24 for t in mesh_result["times"]]

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        pulse_hours,
        pulse_result["site_power"],
        label="Pulse Site Power",
        linewidth=2,
    )

    ax.plot(
        mesh_hours,
        mesh_result["site_power"],
        label="Mesh Site Power",
        linewidth=2,
        linestyle="--",
    )

    ax.axhline(
        grid_limit_kw,
        linestyle="-.",
        label="Grid Limit",
    )

    ax.set_xlabel("Hour")
    ax.set_ylabel("Power (kW)")
    ax.set_title("Pulse vs Mesh — Site Power Over Time")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.10)
    return fig

def build_mesh_truck_timeline_chart(mesh_result: dict, selected_truck: str):
    trace_df = mesh_result["trace_df"].copy()
    truck_df = trace_df[trace_df["truck"] == selected_truck].copy()

    if truck_df.empty:
        return None

    times = truck_df["time"].tolist()
    allocated = truck_df["allocated_kw"].fillna(0).tolist()
    desired = truck_df["desired_kw"].fillna(0).tolist()
    mesh_factor = truck_df["mesh_factor"].fillna(0).tolist()
    wait_steps = truck_df["wait_steps"].fillna(0).tolist()

    fig, ax1 = plt.subplots(figsize=(10, 4))

    ax1.plot(times, allocated, label="Allocated kW", linewidth=2)
    ax1.plot(times, desired, label="Desired kW", linewidth=2, linestyle="--")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Power (kW)")
    ax1.set_title(f"Mesh Truck Timeline — {selected_truck}")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(times, mesh_factor, label="Mesh Factor", linewidth=2, linestyle=":")
    ax2.plot(times, wait_steps, label="Wait Steps", linewidth=2, linestyle="-.")
    ax2.set_ylabel("Factor / Wait")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.10)
    return fig

def build_scarcity_plot(pulse_result, grid_limit_kw):

    trace_df = pulse_result["trace_df"]

    site_rows = (
         trace_df[trace_df["truck"] == "SITE_TOTAL"]
         .sort_values("time")
         .groupby("time", as_index=False)
         .last()
    )

    times = site_rows["time"]
    pressure = site_rows["allocated_kw"] / grid_limit_kw

    fig, ax = plt.subplots(figsize=(10,4))

    ax.plot(times, pressure)

    ax.axhline(1.0, linestyle="--")

    ax.set_title("Scarcity Pressure Over Time")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Pressure")

    ax.grid(alpha=0.3)

    return fig

def build_pulse_narrator(pulse_result: dict, grid_limit_kw: float) -> list[str]:
    trace_df = pulse_result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"]

    events = []
    prev_pressure = 0.0
    prev_battery = 0.0
    prev_future_pressure = 0.0
    prev_effective_grid_limit = grid_limit_kw

    for _, row in site_rows.iterrows():
        t = row["time"]
        power = row["allocated_kw"]
        battery = row["battery_discharge_kw"]
        future_pressure = row.get("future_pressure", 0.0)
        reserve_target = row.get("reserve_target_kwh", 0.0)
        stress_mode = row.get("stress_mode", "None")
        effective_grid_limit_kw = row.get("effective_grid_limit_kw", grid_limit_kw)

        pressure = power / grid_limit_kw if grid_limit_kw > 0 else 0.0

        if (
            stress_mode == "Grid Collapse"
            and effective_grid_limit_kw < prev_effective_grid_limit
        ):
            events.append(
                f"{t:.1f} — grid collapse detected, effective limit reduced to {effective_grid_limit_kw:.1f} kW"
            )

        if pressure > 1.2 and prev_pressure <= 1.2:
            events.append(f"{t:.1f} — grid pressure rising")

        if pressure > 1.5 and prev_pressure <= 1.5:
            events.append(f"{t:.1f} — critical scarcity detected")

        if battery > 0 and prev_battery == 0:
            events.append(f"{t:.1f} — battery engaged to support demand")

        if future_pressure > 1.1 and prev_future_pressure <= 1.1:
            events.append(
                f"{t:.1f} — Pulse starts protecting battery reserve ({reserve_target:.1f} kWh) due to rising future pressure"
            )

        prev_pressure = pressure
        prev_battery = battery
        prev_future_pressure = future_pressure
        prev_effective_grid_limit = effective_grid_limit_kw

    truck_rows = trace_df[trace_df["truck"] != "SITE_TOTAL"]
    if not truck_rows.empty:
        top = truck_rows.sort_values("allocated_kw", ascending=False).iloc[0]
        events.append(
            f"{top['time']:.1f} — {top['truck']} prioritised due to urgency {top['urgency']:.1f} and risk {top['deadline_risk']:.1f}"
        )

    return events

def load_scenario_into_state(scenario_name: str) -> None:
    preset = SCENARIO_PRESETS[scenario_name]

    st.session_state.selected_scenario = scenario_name
    st.session_state.grid_limit_kw = preset["grid_limit_kw"]
    st.session_state.battery_capacity_kwh = preset["battery_capacity_kwh"]
    st.session_state.battery_initial_soc_kwh = preset["battery_initial_soc_kwh"]
    st.session_state.battery_max_discharge_kw = preset["battery_max_discharge_kw"]
    st.session_state.battery_max_charge_kw = preset["battery_max_charge_kw"]

    for i, tr in enumerate(preset["trucks"]):
        st.session_state[f"name_{i}"] = tr.name
        st.session_state[f"arr_{i}"] = tr.arrival
        st.session_state[f"dep_{i}"] = tr.departure
        st.session_state[f"eng_{i}"] = int(tr.energy_needed)
        st.session_state[f"pow_{i}"] = int(tr.max_power)
        

def build_dispatch_radar_comparison_chart(radar_rows: list[dict]):
    if len(radar_rows) < 2:
        return None

    labels = [
        "Urgency",
        "Risk",
        "Future",
        "Price Penalty",
        "Battery Penalty",
    ]

    import math
    angles = [n / float(len(labels)) * 2 * math.pi for n in range(len(labels))]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for row in radar_rows[:2]:
        values = [
            row["urgency_component"],
            row["risk_component"],
            row["future_component"],
            row["price_penalty"],
            row["battery_penalty"],
        ]
        values += values[:1]

        ax.plot(
            angles,
            values,
            linewidth=2,
            label=f"{row['truck']} ({row['dispatch_score']:.2f})",
        )
        ax.fill(angles, values, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title("Pulse Decision Radar Comparison", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.10))
    ax.grid(alpha=0.3)

    return fig      

def build_scenario_report_card(
    selected_scenario: str,
    stress_mode: str,
    naive_score: dict,
    pulse_score: dict,
    pulse_result: dict,
) -> dict:
    battery_final_soc = (
        pulse_result["battery_soc_trace"][-1]
        if pulse_result["battery_soc_trace"]
        else 0.0
    )

    peak_reduction = round(
        naive_score["peak_power_kw"] - pulse_score["peak_power_kw"], 1
    )
    overload_reduction = (
        naive_score["overload_steps"] - pulse_score["overload_steps"]
    )
    missed_reduction = (
        naive_score["missed_trucks"] - pulse_score["missed_trucks"]
    )
    cost_reduction = round(
        naive_score["energy_cost_eur"] - pulse_score["energy_cost_eur"], 2
    )

    if pulse_score["missed_trucks"] == 0 and pulse_score["overload_steps"] == 0:
        verdict = "Strong"
    elif overload_reduction > 0 or missed_reduction > 0:
        verdict = "Improved"
    else:
        verdict = "Weak"

    return {
        "Scenario": selected_scenario,
        "Stress Mode": stress_mode,
        "Peak Reduction (kW)": peak_reduction,
        "Overload Reduction": overload_reduction,
        "Missed Reduction": missed_reduction,
        "Cost Reduction (€)": cost_reduction,
        "Final Battery SOC (kWh)": round(battery_final_soc, 1),
        "Verdict": verdict,
    }

def build_best_run_summary(run_history: list[dict]) -> dict | None:
    if not run_history:
        return None

    df = pd.DataFrame(run_history)

    best_peak = df.loc[df["Peak Reduction (kW)"].idxmax()]
    best_cost = df.loc[df["Cost Reduction (€)"].idxmax()]

    verdict_rank = {"Weak": 0, "Improved": 1, "Strong": 2}
    df["_verdict_rank"] = df["Verdict"].map(verdict_rank)
    best_overall = df.sort_values(
        by=["_verdict_rank", "Peak Reduction (kW)", "Cost Reduction (€)"],
        ascending=False,
    ).iloc[0]

    return {
        "best_peak": best_peak.to_dict(),
        "best_cost": best_cost.to_dict(),
        "best_overall": best_overall.to_dict(),
    }  

# ============================================================
# DECISION / EXPLANATION ENGINE
# ============================================================

def build_live_explanation(pulse_result: dict, grid_limit_kw: float) -> list[str]:
    trace_df = pulse_result["trace_df"]

    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"]
    if site_rows.empty:
        return ["No Pulse activity yet."]

    latest_site = site_rows.iloc[-1]
    latest_time = latest_site["time"]
    latest_alloc = latest_site["allocated_kw"]
    latest_battery = latest_site["battery_discharge_kw"]
    latest_price = latest_site["energy_price_eur_per_kwh"]
    latest_future_pressure = latest_site.get("future_pressure", 0.0)
    latest_reserve_target = latest_site.get("reserve_target_kwh", 0.0)
    latest_soc = latest_site.get("battery_soc_kwh", 0.0)

    truck_rows = trace_df[
        (trace_df["time"] == latest_time) &
        (trace_df["truck"] != "SITE_TOTAL")
    ].copy()

    truck_rows = truck_rows.sort_values(by="allocated_kw", ascending=False)

    explanations = []

    # Algemene toestand
    if latest_alloc > grid_limit_kw:
        explanations.append(
            f"Pulse is serving {latest_alloc:.1f} kW above the {grid_limit_kw:.1f} kW grid limit by using battery support."
        )
    else:
        explanations.append(
            f"Pulse is keeping total site demand at {latest_alloc:.1f} kW within the {grid_limit_kw:.1f} kW grid limit."
        )

    # Batterijgebruik + reserve
    if latest_battery > 0:
        explanations.append(
            f"The battery is discharging at {latest_battery:.1f} kW while preserving a reserve target of {latest_reserve_target:.1f} kWh."
        )
    else:
        explanations.append(
            f"Pulse is not using the battery right now and is preserving a reserve target of {latest_reserve_target:.1f} kWh."
        )

    # Future pressure
    if latest_future_pressure >= 1.4:
        explanations.append(
            f"Future pressure is high ({latest_future_pressure:.2f}), so Pulse is protecting battery reserve for expected later scarcity."
        )
    elif latest_future_pressure >= 1.1:
        explanations.append(
            f"Future pressure is elevated ({latest_future_pressure:.2f}), so Pulse is balancing current charging against future reserve needs."
        )
    else:
        explanations.append(
            f"Future pressure is low ({latest_future_pressure:.2f}), so Pulse can allocate more freely without jeopardising later stability."
        )

    # Energieprijs
    if latest_price >= 0.25:
        explanations.append(
            f"Energy price is high (€{latest_price:.2f}/kWh), so Pulse is favouring urgent trucks and avoiding unnecessary charging."
        )
    elif latest_price <= 0.15:
        explanations.append(
            f"Energy price is low (€{latest_price:.2f}/kWh), so Pulse can charge more freely at lower economic penalty."
        )
    else:
        explanations.append(
            f"Energy price is moderate (€{latest_price:.2f}/kWh), so Pulse is balancing cost and urgency."
        )

    # Top 2 trucks
    if not truck_rows.empty:
        top_rows = truck_rows.head(2)

        for _, row in top_rows.iterrows():
            truck_name = row["truck"]
            alloc_kw = row["allocated_kw"]
            risk = row["deadline_risk"]
            urg = row["urgency"]

            explanations.append(
                f"{truck_name} is receiving {alloc_kw:.1f} kW because its urgency is {urg:.1f} and deadline risk is {risk:.1f}."
            )

    # Batterijreserve duiden
    if latest_soc <= latest_reserve_target + 5:
        explanations.append(
            "Battery state of charge is close to the reserve threshold, so Pulse is becoming more conservative with discharge."
        )
    else:
        explanations.append(
            "Battery state of charge remains above reserve, so Pulse still has flexibility to buffer future peaks."
        )

    return explanations


def build_current_decision_text(pulse_result: dict, grid_limit_kw: float) -> str:
    trace_df = pulse_result["trace_df"]

    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"]
    if site_rows.empty:
        return "Pulse has no active decision at the moment."

    latest_site = site_rows.iloc[-1]
    latest_time = latest_site["time"]
    latest_alloc = latest_site["allocated_kw"]
    latest_battery = latest_site["battery_discharge_kw"]
    latest_price = latest_site["energy_price_eur_per_kwh"]
    latest_future_pressure = latest_site.get("future_pressure", 0.0)
    latest_reserve_target = latest_site.get("reserve_target_kwh", 0.0)

    truck_rows = trace_df[
        (trace_df["time"] == latest_time) &
        (trace_df["truck"] != "SITE_TOTAL")
    ].copy()

    if truck_rows.empty:
        return "Pulse has no active trucks to prioritise right now."

    truck_rows = truck_rows.sort_values(
        by=["allocated_kw", "deadline_risk", "urgency"],
        ascending=[False, False, False],
    )

    top_trucks = truck_rows["truck"].head(2).tolist()
    price_label = "high" if latest_price >= 0.25 else "low" if latest_price <= 0.15 else "moderate"

    if latest_battery > 0:
        return (
            f"Pulse is prioritising {', '.join(top_trucks)} while using {latest_battery:.1f} kW of battery support. "
            f"Future pressure is {latest_future_pressure:.2f}, so Pulse keeps a reserve target of {latest_reserve_target:.1f} kWh "
            f"while managing current demand ({latest_alloc:.1f} kW) under {price_label} energy pricing."
        )

    return (
        f"Pulse is prioritising {', '.join(top_trucks)} without battery discharge. "
        f"Future pressure is {latest_future_pressure:.2f}, so Pulse is preserving a reserve target of {latest_reserve_target:.1f} kWh "
        f"while keeping site demand ({latest_alloc:.1f} kW) within the {grid_limit_kw:.1f} kW grid limit under {price_label} pricing."
    )


def build_pulse_verdict(
    naive_score: dict,
    pulse_score: dict,
    grid_limit_kw: float,
    pulse_result: dict,
) -> tuple[str, str]:
    peak_reduction = naive_score["peak_power_kw"] - pulse_score["peak_power_kw"]
    overload_reduction = naive_score["overload_steps"] - pulse_score["overload_steps"]
    missed_reduction = naive_score["missed_trucks"] - pulse_score["missed_trucks"]
    cost_reduction = naive_score["energy_cost_eur"] - pulse_score["energy_cost_eur"]

    battery_used_peak = max(pulse_result["battery_power"]) if pulse_result["battery_power"] else 0.0
    battery_final_soc = pulse_result["battery_soc_trace"][-1] if pulse_result["battery_soc_trace"] else 0.0

    if pulse_score["overload_steps"] == 0 and pulse_score["missed_trucks"] == 0:
        return (
            "success",
            (
                f"Pulse prevented overload, completed all truck departures, and reduced peak demand by "
                f"{peak_reduction:.1f} kW. Estimated energy cost improvement: €{cost_reduction:.2f}. "
                f"Battery peak support reached {battery_used_peak:.1f} kW, with {battery_final_soc:.1f} kWh remaining."
            ),
        )

    if overload_reduction > 0 or missed_reduction > 0:
        return (
            "warning",
            (
                f"Pulse improved depot performance by reducing peak demand by {peak_reduction:.1f} kW "
                f"and improving truck completion outcomes, but some constraints remain. "
                f"Missed trucks: {pulse_score['missed_trucks']}, overload steps: {pulse_score['overload_steps']}. "
                f"Battery final SOC: {battery_final_soc:.1f} kWh."
            ),
        )

    return (
        "error",
        (
            f"Pulse is currently not resolving the scenario effectively. Peak demand remains high, "
            f"missed trucks = {pulse_score['missed_trucks']}, and overload steps = {pulse_score['overload_steps']}. "
            f"This likely indicates insufficient grid capacity, battery support, or charger flexibility."
        ),
    )

def build_radar_comparison_explanation(radar_rows: list[dict]) -> str:
    if len(radar_rows) < 2:
        return "Not enough active trucks for comparison."

    a = radar_rows[0]
    b = radar_rows[1]

    reasons = []

    if a["risk_component"] > b["risk_component"]:
        reasons.append("higher deadline risk")
    if a["urgency_component"] > b["urgency_component"]:
        reasons.append("higher urgency")
    if a["future_component"] > b["future_component"]:
        reasons.append("stronger future-pressure weighting")
    if a["price_penalty"] < b["price_penalty"]:
        reasons.append("lower price penalty")
    if a["battery_penalty"] < b["battery_penalty"]:
        reasons.append("lower battery penalty")

    if not reasons:
        return (
            f"{a['truck']} outranks {b['truck']} mainly because its total dispatch score "
            f"is higher ({a['dispatch_score']:.2f} vs {b['dispatch_score']:.2f})."
        )

    return (
        f"{a['truck']} outranks {b['truck']} mainly due to "
        f"{', '.join(reasons)} "
        f"({a['dispatch_score']:.2f} vs {b['dispatch_score']:.2f})."
    )

# ============================================================
# VISUALIZATION HELPERS
# ============================================================

def build_scarcity_series(pulse_result: dict, grid_limit_kw: float) -> list[float]:
    trace_df = pulse_result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"].copy()

    if site_rows.empty:
        return []

    # Zorg voor exact één row per timestep
    site_rows = (
        site_rows.sort_values("time")
        .groupby("time", as_index=False)
        .last()
    )

    series = []
    for _, row in site_rows.iterrows():
        allocated_kw = row["allocated_kw"]
        battery_kw = row["battery_discharge_kw"]
        total_supply = grid_limit_kw + battery_kw

        if total_supply <= 0:
            series.append(0.0)
        else:
            series.append(round(allocated_kw / total_supply, 2))

    return series

def build_case_power_comparison_chart(result_a: dict, result_b: dict, label_a: str, label_b: str):
    times_a = [t if t < 24 else t - 24 for t in result_a["times"]]
    times_b = [t if t < 24 else t - 24 for t in result_b["times"]]

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(times_a, result_a["site_power"], label=f"{label_a} — Site Power", linewidth=2)
    ax.plot(times_b, result_b["site_power"], label=f"{label_b} — Site Power", linewidth=2, linestyle="--")

    ax.set_title("Case Comparison — Site Power")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Power (kW)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.10)
    return fig

def log_operator_event(
    event_type: str,
    override_mode: str,
    selected_scenario: str,
    stress_mode: str,
    replay_time: float | None = None,
    agent_policy_mode: str | None = None,
) -> None:
    st.session_state["operator_event_log"].append({
        "event_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "event_type": event_type,
        "override_mode": override_mode,
        "scenario": selected_scenario,
        "stress_mode": stress_mode,
        "replay_time": replay_time,
        "agent_policy_mode": agent_policy_mode,
    })

def save_current_case(
    case_name: str,
    selected_scenario: str,
    stress_mode: str,
    grid_limit_kw: float,
    battery_capacity_kwh: float,
    battery_initial_soc_kwh: float,
    battery_max_discharge_kw: float,
    battery_max_charge_kw: float,
    trucks: list,
    agent_policy_mode: str,
) -> None:
    case_payload = {
        "case_name": case_name,
        "saved_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "selected_scenario": selected_scenario,
        "stress_mode": stress_mode,
        "grid_limit_kw": grid_limit_kw,
        "battery_capacity_kwh": battery_capacity_kwh,
        "battery_initial_soc_kwh": battery_initial_soc_kwh,
        "battery_max_discharge_kw": battery_max_discharge_kw,
        "battery_max_charge_kw": battery_max_charge_kw,
        "agent_policy_mode": agent_policy_mode,
        "agent_override_mode": st.session_state.get("agent_override_mode", "None"),
        "toggle_fairness_active": st.session_state.get("toggle_fairness_active", True),
        "toggle_battery_protection_active": st.session_state.get("toggle_battery_protection_active", True),
        "toggle_price_sensitivity_active": st.session_state.get("toggle_price_sensitivity_active", True),
        "toggle_deadline_rescue_active": st.session_state.get("toggle_deadline_rescue_active", True),
        "trucks": [
            {
                "name": tr.name,
                "arrival": tr.arrival,
                "departure": tr.departure,
                "energy_needed": tr.energy_needed,
                "max_power": tr.max_power,
            }
            for tr in trucks
        ],
    }

    st.session_state["saved_cases"].append(case_payload)

def load_saved_case(case_payload: dict) -> None:
    st.session_state["selected_scenario"] = case_payload["selected_scenario"]
    st.session_state["grid_limit_kw"] = int(case_payload["grid_limit_kw"])
    st.session_state["battery_capacity_kwh"] = int(case_payload["battery_capacity_kwh"])
    st.session_state["battery_initial_soc_kwh"] = int(case_payload["battery_initial_soc_kwh"])
    st.session_state["battery_max_discharge_kw"] = int(case_payload["battery_max_discharge_kw"])
    st.session_state["battery_max_charge_kw"] = int(case_payload["battery_max_charge_kw"])
    st.session_state["agent_policy_mode"] = case_payload.get("agent_policy_mode", "Balanced")
    st.session_state["agent_override_mode"] = case_payload.get("agent_override_mode", "None")

    st.session_state["toggle_fairness_active"] = case_payload.get("toggle_fairness_active", True)
    st.session_state["toggle_battery_protection_active"] = case_payload.get("toggle_battery_protection_active", True)
    st.session_state["toggle_price_sensitivity_active"] = case_payload.get("toggle_price_sensitivity_active", True)
    st.session_state["toggle_deadline_rescue_active"] = case_payload.get("toggle_deadline_rescue_active", True)

    for i, tr in enumerate(case_payload.get("trucks", [])):
        st.session_state[f"name_{i}"] = tr["name"]
        st.session_state[f"arr_{i}"] = float(tr["arrival"])
        st.session_state[f"dep_{i}"] = float(tr["departure"])
        st.session_state[f"eng_{i}"] = int(tr["energy_needed"])
        st.session_state[f"pow_{i}"] = int(tr["max_power"])

    st.session_state["stress_mode"] = case_payload.get("stress_mode", "None")

def build_plot(naive: dict, pulse: dict, grid_limit_kw: float):
    naive_hours = [t if t < 24 else t - 24 for t in naive["times"]]

    pulse_site_rows = pulse["trace_df"][pulse["trace_df"]["truck"] == "SITE_TOTAL"].copy()
    pulse_site_rows = (
        pulse_site_rows.sort_values("time")
        .groupby("time", as_index=False)
        .last()
    )

    pulse_hours = [
        t if t < 24 else t - 24
        for t in pulse_site_rows["time"].tolist()
    ]

    scarcity_series = build_scarcity_series(pulse, grid_limit_kw)

    fig, ax1 = plt.subplots(figsize=(7, 4))

    ax1.plot(naive_hours, naive["site_power"], label="Without Pulse — Site Power", linewidth=2)
    ax1.plot(pulse_hours, pulse_site_rows["allocated_kw"], label="With Pulse — Site Power", linewidth=2)
    ax1.plot(pulse_hours, pulse_site_rows["grid_power_kw"], label="With Pulse — Grid Power", linewidth=2, linestyle="--")
    ax1.plot(pulse_hours, pulse_site_rows["battery_discharge_kw"], label="With Pulse — Battery Discharge", linewidth=2, linestyle=":")
    ax1.axhline(grid_limit_kw, linestyle="-.", label="Grid limit")

    ax1.set_xlabel("Hour")
    ax1.set_ylabel("Power (kW)")
    ax1.set_title("Pulse Depot Simulator — Power Flows")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(pulse_hours, scarcity_series, label="Scarcity Pressure", linewidth=2)
    ax2.axhline(1.0, linestyle="--")
    ax2.set_ylabel("Scarcity Pressure")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.10)
    return fig


def build_battery_soc_plot(pulse: dict):
    pulse_hours = [t if t < 24 else t - 24 for t in pulse["times"]]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(pulse_hours, pulse["battery_soc_trace"], label="Battery SOC (kWh)", linewidth=2)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Battery SOC (kWh)")
    ax.set_title("Battery State of Charge Over Time")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.10)
    return fig


def build_scarcity_timeline_df(pulse_result: dict, grid_limit_kw: float) -> pd.DataFrame:
    trace_df = pulse_result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"].copy()

    rows = []
    for _, row in site_rows.iterrows():
        allocated_kw = row["allocated_kw"]
        battery_kw = row["battery_discharge_kw"]
        total_supply = grid_limit_kw + battery_kw

        if total_supply <= 0:
            pressure = 0.0
        else:
            pressure = round(allocated_kw / total_supply, 2)

        if pressure < 0.8:
            state = "RELAXED"
        elif pressure < 1.0:
            state = "NEAR CONSTRAINT"
        else:
            state = "SCARCE"

        rows.append(
            {
                "Time": row["time"],
                "Scarcity Pressure": pressure,
                "State": state,
            }
        )

    return pd.DataFrame(rows)

def style_override_timeline(df: pd.DataFrame):
    def color_override(val):
        if val == "Force Deadline Mode":
            return "background-color: #722ed1; color: white;"
        elif val == "Protect Battery Now":
            return "background-color: #faad14; color: black;"
        elif val == "Boost Fairness":
            return "background-color: #1677ff; color: white;"
        elif val == "Economic Mode":
            return "background-color: #13c2c2; color: black;"
        elif val == "None":
            return "background-color: #52c41a; color: black;"
        return ""

    return (
        df.style
        .applymap(color_override, subset=["operator_override_mode"])
        .format({
            "grid_power_kw": "{:.1f}",
            "battery_soc_kwh": "{:.1f}",
            "future_pressure": "{:.2f}",
        })
    )

def style_policy_comparison(df: pd.DataFrame):
    def highlight_best(series):
        name = series.name
        styles = [""] * len(series)

        if name in ["Peak Power (kW)", "Overload Steps", "Missed Trucks", "Energy Cost (€)", "Battery Used (kWh)"]:
            best_idx = series.astype(float).argmin()
            styles[best_idx] = "background-color: #52c41a; color: black;"
        elif name in ["Completion Rate (%)", "Energy Delivered (kWh)", "Final SOC (kWh)"]:
            best_idx = series.astype(float).argmax()
            styles[best_idx] = "background-color: #52c41a; color: black;"

        return styles

    return (
        df.style
        .apply(highlight_best, subset=[
            "Peak Power (kW)",
            "Overload Steps",
            "Missed Trucks",
            "Completion Rate (%)",
            "Energy Cost (€)",
            "Energy Delivered (kWh)",
            "Battery Used (kWh)",
            "Final SOC (kWh)",
        ])
        .format({
            "Peak Power (kW)": "{:.1f}",
            "Completion Rate (%)": "{:.1f}",
            "Energy Cost (€)": "{:.2f}",
            "Energy Delivered (kWh)": "{:.1f}",
            "Battery Used (kWh)": "{:.1f}",
            "Final SOC (kWh)": "{:.1f}",
        })
    )


def style_agent_timeline(df: pd.DataFrame):
    def color_action(val):
        if val == "protect_battery":
            return "background-color: #faad14; color: black;"
        elif val == "rescue_starving_trucks":
            return "background-color: #ff4d4f; color: white;"
        elif val == "push_completion":
            return "background-color: #722ed1; color: white;"
        elif val == "reduce_price_exposure":
            return "background-color: #13c2c2; color: black;"
        elif val == "hold":
            return "background-color: #52c41a; color: black;"
        return ""

    return (
        df.style
        .applymap(color_action, subset=["agent_action"])
        .format({
            "future_pressure": "{:.2f}",
            "reserve_target_kwh": "{:.1f}",
            "battery_soc_kwh": "{:.1f}",
            "grid_power_kw": "{:.1f}",
            "effective_grid_limit_kw": "{:.1f}",
            "risk_boost": "{:.2f}",
            "future_boost": "{:.2f}",
            "battery_penalty_boost": "{:.2f}",
            "price_penalty_boost": "{:.2f}",
            "fairness_boost": "{:.2f}",
        })
    )

def style_priority_queue(df: pd.DataFrame):
    def color_deadline_risk(val):
        if val >= 80:
            return "background-color: #ff4d4f; color: white;"
        elif val >= 40:
            return "background-color: #faad14; color: black;"
        return "background-color: #52c41a; color: black;"

    def color_urgency(val):
        if val >= 80:
            return "background-color: #ff7875; color: white;"
        elif val >= 40:
            return "background-color: #ffd666; color: black;"
        return ""

    return (
        df.style
        .applymap(color_deadline_risk, subset=["Deadline Risk"])
        .applymap(color_urgency, subset=["Urgency"])
        .format({
            "Allocated kW": "{:.1f}",
            "Urgency": "{:.1f}",
            "Deadline Risk": "{:.1f}",
            "Remaining kWh After Step": "{:.1f}",
        })
    )


def style_scarcity_timeline(df: pd.DataFrame):
    def color_state(val):
        if val == "RELAXED":
            return "background-color: #52c41a; color: black;"
        elif val == "NEAR CONSTRAINT":
            return "background-color: #faad14; color: black;"
        elif val == "SCARCE":
            return "background-color: #ff4d4f; color: white;"
        return ""

    return (
        df.style
        .applymap(color_state, subset=["State"])
        .format({"Scarcity Pressure": "{:.2f}"})
    )

def build_priority_queue(pulse_result):
    trace_df = pulse_result["trace_df"]

    truck_rows = trace_df[trace_df["truck"] != "SITE_TOTAL"].copy()
    if truck_rows.empty:
        return None

    latest_time = truck_rows["time"].max()

    current_rows = truck_rows[truck_rows["time"] == latest_time]

    if current_rows.empty:
        return None

    df = current_rows.copy()

    df = df.sort_values(
        by=["deadline_risk", "urgency"],
        ascending=False
    )

    return df[[
        "truck",
        "allocated_kw",
        "urgency",
        "deadline_risk",
        "dispatch_score",
        "remaining_kwh_after_step"
    ]]

def compute_scarcity_pressure(
    pulse_result: dict,
    grid_limit_kw: float,
) -> tuple[float, float]:
    trace_df = pulse_result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"]

    pressures = []

    for _, row in site_rows.iterrows():
        allocated_kw = row["allocated_kw"]
        battery_kw = row["battery_discharge_kw"]
        total_supply = grid_limit_kw + battery_kw

        if total_supply > 0:
            pressures.append(allocated_kw / total_supply)

    if not pressures:
        return 0.0, 0.0

    peak_pressure = max(pressures)
    avg_pressure = sum(pressures) / len(pressures)

    return round(peak_pressure, 2), round(avg_pressure, 2)

def build_control_room_status(
    pulse_result: dict,
    grid_limit_kw: float,
) -> tuple[str, str]:
    peak_scarcity_pressure, avg_scarcity_pressure = compute_scarcity_pressure(
        pulse_result,
        grid_limit_kw,
    )

    battery_final_soc = (
        pulse_result["battery_soc_trace"][-1]
        if pulse_result["battery_soc_trace"]
        else 0.0
    )

    missed_trucks = len(pulse_result["missed"])

    if peak_scarcity_pressure >= 1.5 or missed_trucks > 0:
        return (
            "critical",
            (
                f"🔴 Critical Scarcity — Peak pressure reached {peak_scarcity_pressure:.2f}. "
                f"Missed trucks: {missed_trucks}. Final battery SOC: {battery_final_soc:.1f} kWh."
            ),
        )

    if peak_scarcity_pressure >= 1.0 or battery_final_soc < 50:
        return (
            "warning",
            (
                f"🟠 High Demand — Peak pressure reached {peak_scarcity_pressure:.2f}. "
                f"Battery reserve is tightening at {battery_final_soc:.1f} kWh."
            ),
        )

    return (
        "stable",
        (
            f"🟢 Stable — Peak pressure remained at {peak_scarcity_pressure:.2f}. "
            f"All current constraints are under control."
        ),
    )

def build_scarcity_heatmap_html(pulse_result: dict, grid_limit_kw: float) -> str:
    trace_df = pulse_result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"].copy()

    if site_rows.empty:
        return "<p>No scarcity data available.</p>"

    blocks = []

    for _, row in site_rows.iterrows():
        t = row["time"]
        allocated_kw = row["allocated_kw"]
        battery_kw = row["battery_discharge_kw"]
        total_supply = grid_limit_kw + battery_kw

        pressure = 0.0 if total_supply <= 0 else allocated_kw / total_supply

        if pressure < 0.8:
            color = "#52c41a"   # groen
            label = "RELAXED"
        elif pressure < 1.0:
            color = "#faad14"   # oranje
            label = "NEAR"
        else:
            color = "#ff4d4f"   # rood
            label = "SCARCE"

        blocks.append(
            f"""
            <div style="
                display:inline-block;
                width:42px;
                height:42px;
                margin:4px;
                border-radius:8px;
                background:{color};
                color:white;
                text-align:center;
                font-size:11px;
                line-height:1.15;
                padding-top:6px;
                font-weight:600;
            " title="Time {t:.1f} | Pressure {pressure:.2f} | {label}">
                {t:.1f}<br>{pressure:.2f}
            </div>
            """
        )

    html = f"""
    <div style="display:flex; flex-wrap:wrap; align-items:flex-start;">
        {''.join(blocks)}
    </div>
    """

    return html

def build_truck_reasoning_text(truck_row: pd.Series) -> str:
    truck_name = truck_row.get("truck", "Unknown")
    allocated_kw = float(truck_row.get("allocated_kw", 0.0) or 0.0)
    urgency_val = float(truck_row.get("urgency", 0.0) or 0.0)
    risk_val = float(truck_row.get("deadline_risk", 0.0) or 0.0)
    score_val = float(truck_row.get("dispatch_score", 0.0) or 0.0)
    desired_kw = float(truck_row.get("desired_kw", 0.0) or 0.0)
    request_kw = float(truck_row.get("requested_kw", 0.0) or 0.0)
    shortage_kw = float(truck_row.get("shortage_kw", 0.0) or 0.0)
    wait_steps = int(truck_row.get("wait_steps", 0) or 0)
    skipped = bool(truck_row.get("skipped", False))
    charger = truck_row.get("assigned_charger", None)

    reasons = []

    if skipped:
        reasons.append(f"{truck_name} was skipped in this timestep.")
    else:
        reasons.append(f"{truck_name} stayed eligible for charging.")

    if allocated_kw > 0:
        reasons.append(f"It received {allocated_kw:.1f} kW.")
    else:
        reasons.append("It received no power in this timestep.")

    if desired_kw > 0:
        reasons.append(f"Desired power was {desired_kw:.1f} kW.")
    if request_kw > 0:
        reasons.append(f"Requested charger power was {request_kw:.1f} kW.")
    if shortage_kw > 0:
        reasons.append(f"Shortage reached {shortage_kw:.1f} kW.")

    if urgency_val > 0:
        reasons.append(f"Urgency was {urgency_val:.1f}.")
    if risk_val > 0:
        reasons.append(f"Deadline risk was {risk_val:.1f}.")
    if score_val > 0:
        reasons.append(f"Dispatch score was {score_val:.2f}.")

    if wait_steps > 0:
        reasons.append(f"It had waited for {wait_steps} step(s).")

    if charger and str(charger).strip():
        reasons.append(f"It was mapped to charger {charger}.")

    return " ".join(reasons)

def build_time_snapshot(pulse_result, selected_time):
    trace_df = pulse_result["trace_df"]

    rows = trace_df[
        (trace_df["time"] == selected_time) &
        (trace_df["truck"] != "SITE_TOTAL")
    ]

    site = trace_df[
        (trace_df["time"] == selected_time) &
        (trace_df["truck"] == "SITE_TOTAL")
    ]

    if site.empty:
        return None, None

    site_row = site.iloc[0]
    return rows.copy(), site_row

def build_pulse_decisions(
    pulse_result: dict,
    grid_limit_kw: float,
) -> list[dict]:
    trace_df = pulse_result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"]

    if site_rows.empty:
        return []

    latest_site = site_rows.iloc[-1]

    latest_alloc = latest_site["allocated_kw"]
    latest_battery = latest_site["battery_discharge_kw"]
    latest_price = latest_site["energy_price_eur_per_kwh"]
    latest_future_pressure = latest_site.get("future_pressure", 0.0)
    latest_reserve_target = latest_site.get("reserve_target_kwh", 0.0)
    latest_soc = latest_site.get("battery_soc_kwh", 0.0)

    decisions = []

    current_pressure = latest_alloc / grid_limit_kw if grid_limit_kw > 0 else 0.0

    if current_pressure >= 1.0:
        decisions.append(
            {
                "Decision": "Prioritize urgent trucks",
                "Status": "ACTIVE",
                "Reason": f"Current scarcity pressure is {current_pressure:.2f}.",
            }
        )

    if latest_battery > 0:
        decisions.append(
            {
                "Decision": "Activate battery support",
                "Status": "ACTIVE",
                "Reason": f"Battery is discharging at {latest_battery:.1f} kW.",
            }
        )
    else:
        decisions.append(
            {
                "Decision": "Activate battery support",
                "Status": "STANDBY",
                "Reason": "Grid capacity is sufficient at this moment.",
            }
        )

    if latest_future_pressure >= 1.1:
        decisions.append(
            {
                "Decision": "Protect battery reserve",
                "Status": "ACTIVE",
                "Reason": (
                    f"Future pressure is {latest_future_pressure:.2f}, "
                    f"reserve target is {latest_reserve_target:.1f} kWh."
                ),
            }
        )
    else:
        decisions.append(
            {
                "Decision": "Protect battery reserve",
                "Status": "LOW",
                "Reason": f"Future pressure is only {latest_future_pressure:.2f}.",
            }
        )

    if latest_price >= 0.25:
        decisions.append(
            {
                "Decision": "Delay low-priority charging",
                "Status": "ACTIVE",
                "Reason": f"Energy price is high at €{latest_price:.2f}/kWh.",
            }
        )
    else:
        decisions.append(
            {
                "Decision": "Delay low-priority charging",
                "Status": "LOW",
                "Reason": f"Energy price is {latest_price:.2f}/kWh.",
            }
        )

    if latest_soc <= latest_reserve_target + 5:
        decisions.append(
            {
                "Decision": "Conserve battery",
                "Status": "ACTIVE",
                "Reason": (
                    f"Battery SOC ({latest_soc:.1f} kWh) is close to reserve "
                    f"target ({latest_reserve_target:.1f} kWh)."
                ),
            }
        )
    else:
        decisions.append(
            {
                "Decision": "Conserve battery",
                "Status": "STANDBY",
                "Reason": f"Battery SOC remains above reserve at {latest_soc:.1f} kWh.",
            }
        )

    return decisions

def style_decision_table(df: pd.DataFrame):
    def color_status(val):
        if val == "ACTIVE":
            return "background-color: #ff4d4f; color: white;"
        elif val == "STANDBY":
            return "background-color: #faad14; color: black;"
        elif val == "LOW":
            return "background-color: #52c41a; color: black;"
        return ""

    return df.style.applymap(color_status, subset=["Status"])

def build_override_timeline_df(mesh_result: dict) -> pd.DataFrame:
    trace_df = mesh_result["trace_df"].copy()

    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"].copy()
    if site_rows.empty:
        return pd.DataFrame()

    site_rows = (
        site_rows.sort_values("time")
        .groupby("time", as_index=False)
        .last()
    )

    for col in [
        "operator_override_mode",
        "operator_override_active",
        "agent_action",
        "agent_label",
        "grid_power_kw",
        "battery_soc_kwh",
        "future_pressure",
    ]:
        if col not in site_rows.columns:
            site_rows[col] = None

    return site_rows[[
        "time",
        "operator_override_mode",
        "operator_override_active",
        "agent_action",
        "agent_label",
        "grid_power_kw",
        "battery_soc_kwh",
        "future_pressure",
    ]].copy()

def build_override_changes_df(override_timeline_df: pd.DataFrame) -> pd.DataFrame:
    if override_timeline_df.empty:
        return pd.DataFrame()

    df = override_timeline_df.copy()
    df["prev_override_mode"] = df["operator_override_mode"].shift(1)

    changes = df[df["operator_override_mode"] != df["prev_override_mode"]].copy()

    return changes[[
        "time",
        "operator_override_mode",
        "agent_action",
        "agent_label",
        "grid_power_kw",
        "battery_soc_kwh",
        "future_pressure",
    ]].reset_index(drop=True)

def build_validation_summary(
    naive_score: dict,
    pulse_score: dict,
    pulse_result: dict,
) -> dict:
    battery_final_soc = (
        pulse_result["battery_soc_trace"][-1]
        if pulse_result["battery_soc_trace"]
        else 0.0
    )

    return {
        "peak_reduction_kw": round(
            naive_score["peak_power_kw"] - pulse_score["peak_power_kw"], 1
        ),
        "overload_reduction": naive_score["overload_steps"] - pulse_score["overload_steps"],
        "missed_reduction": naive_score["missed_trucks"] - pulse_score["missed_trucks"],
        "cost_reduction_eur": round(
            naive_score["energy_cost_eur"] - pulse_score["energy_cost_eur"], 2
        ),
        "final_battery_soc_kwh": round(battery_final_soc, 1),
    }

def run_saved_case(case_payload: dict) -> dict:
    case_trucks = [
        Truck(
            name=tr["name"],
            arrival=float(tr["arrival"]),
            departure=float(tr["departure"]),
            energy_needed=float(tr["energy_needed"]),
            max_power=float(tr["max_power"]),
        )
        for tr in case_payload.get("trucks", [])
    ]

    # tijdelijke state push zodat toggles/override correct meedoen
    old_override = st.session_state.get("agent_override_mode", "None")
    old_fairness = st.session_state.get("toggle_fairness_active", True)
    old_battery = st.session_state.get("toggle_battery_protection_active", True)
    old_price = st.session_state.get("toggle_price_sensitivity_active", True)
    old_deadline = st.session_state.get("toggle_deadline_rescue_active", True)

    st.session_state["agent_override_mode"] = case_payload.get("agent_override_mode", "None")
    st.session_state["toggle_fairness_active"] = case_payload.get("toggle_fairness_active", True)
    st.session_state["toggle_battery_protection_active"] = case_payload.get("toggle_battery_protection_active", True)
    st.session_state["toggle_price_sensitivity_active"] = case_payload.get("toggle_price_sensitivity_active", True)
    st.session_state["toggle_deadline_rescue_active"] = case_payload.get("toggle_deadline_rescue_active", True)

    result = simulate(
        copy.deepcopy(case_trucks),
        mode="mesh",
        grid_limit_kw=float(case_payload["grid_limit_kw"]),
        battery_capacity_kwh=float(case_payload["battery_capacity_kwh"]),
        battery_initial_soc_kwh=float(case_payload["battery_initial_soc_kwh"]),
        battery_max_discharge_kw=float(case_payload["battery_max_discharge_kw"]),
        battery_max_charge_kw=float(case_payload["battery_max_charge_kw"]),
        stress_mode=case_payload.get("stress_mode", "None"),
        agent_policy_mode=case_payload.get("agent_policy_mode", "Balanced"),
    )

    score = build_scorecard(result, float(case_payload["grid_limit_kw"]))
    battery_summary = build_battery_summary(result)

    # restore
    st.session_state["agent_override_mode"] = old_override
    st.session_state["toggle_fairness_active"] = old_fairness
    st.session_state["toggle_battery_protection_active"] = old_battery
    st.session_state["toggle_price_sensitivity_active"] = old_price
    st.session_state["toggle_deadline_rescue_active"] = old_deadline

    return {
        "case_name": case_payload["case_name"],
        "scenario": case_payload.get("selected_scenario", ""),
        "stress_mode": case_payload.get("stress_mode", "None"),
        "policy": case_payload.get("agent_policy_mode", "Balanced"),
        "override": case_payload.get("agent_override_mode", "None"),
        "peak_power_kw": score["peak_power_kw"],
        "overload_steps": score["overload_steps"],
        "missed_trucks": score["missed_trucks"],
        "completion_rate_pct": score["completion_rate_pct"],
        "energy_cost_eur": score["energy_cost_eur"],
        "energy_delivered_kwh": score["energy_delivered_kwh"],
        "battery_used_kwh": score["battery_used_kwh"],
        "final_soc_kwh": battery_summary["final_soc_kwh"],
        "result": result,
    }

def build_case_comparison_df(case_a: dict, case_b: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Case": case_a["case_name"],
            "Scenario": case_a["scenario"],
            "Stress": case_a["stress_mode"],
            "Policy": case_a["policy"],
            "Override": case_a["override"],
            "Peak Power (kW)": case_a["peak_power_kw"],
            "Overload Steps": case_a["overload_steps"],
            "Missed Trucks": case_a["missed_trucks"],
            "Completion Rate (%)": case_a["completion_rate_pct"],
            "Energy Cost (€)": case_a["energy_cost_eur"],
            "Energy Delivered (kWh)": case_a["energy_delivered_kwh"],
            "Battery Used (kWh)": case_a["battery_used_kwh"],
            "Final SOC (kWh)": case_a["final_soc_kwh"],
        },
        {
            "Case": case_b["case_name"],
            "Scenario": case_b["scenario"],
            "Stress": case_b["stress_mode"],
            "Policy": case_b["policy"],
            "Override": case_b["override"],
            "Peak Power (kW)": case_b["peak_power_kw"],
            "Overload Steps": case_b["overload_steps"],
            "Missed Trucks": case_b["missed_trucks"],
            "Completion Rate (%)": case_b["completion_rate_pct"],
            "Energy Cost (€)": case_b["energy_cost_eur"],
            "Energy Delivered (kWh)": case_b["energy_delivered_kwh"],
            "Battery Used (kWh)": case_b["battery_used_kwh"],
            "Final SOC (kWh)": case_b["final_soc_kwh"],
        },
    ])

def style_case_comparison(df: pd.DataFrame):
    def highlight_best(series):
        name = series.name
        styles = [""] * len(series)

        if name in ["Peak Power (kW)", "Overload Steps", "Missed Trucks", "Energy Cost (€)", "Battery Used (kWh)"]:
            best_idx = series.astype(float).argmin()
            styles[best_idx] = "background-color: #52c41a; color: black;"
        elif name in ["Completion Rate (%)", "Energy Delivered (kWh)", "Final SOC (kWh)"]:
            best_idx = series.astype(float).argmax()
            styles[best_idx] = "background-color: #52c41a; color: black;"

        return styles

    return (
        df.style
        .apply(highlight_best, subset=[
            "Peak Power (kW)",
            "Overload Steps",
            "Missed Trucks",
            "Completion Rate (%)",
            "Energy Cost (€)",
            "Energy Delivered (kWh)",
            "Battery Used (kWh)",
            "Final SOC (kWh)",
        ])
        .format({
            "Peak Power (kW)": "{:.1f}",
            "Completion Rate (%)": "{:.1f}",
            "Energy Cost (€)": "{:.2f}",
            "Energy Delivered (kWh)": "{:.1f}",
            "Battery Used (kWh)": "{:.1f}",
            "Final SOC (kWh)": "{:.1f}",
        })
    )

def run_scenario(name: str):
    preset = SCENARIO_PRESETS[name]

    trucks = copy.deepcopy(preset["trucks"])

    naive = simulate(
        copy.deepcopy(trucks),
        mode="naive",
        grid_limit_kw=preset["grid_limit_kw"],
        battery_capacity_kwh=preset["battery_capacity_kwh"],
        battery_initial_soc_kwh=preset["battery_initial_soc_kwh"],
        battery_max_discharge_kw=preset["battery_max_discharge_kw"],
        battery_max_charge_kw=preset["battery_max_charge_kw"],
    )

    pulse = simulate(
        copy.deepcopy(trucks),
        mode="pulse",
        grid_limit_kw=preset["grid_limit_kw"],
        battery_capacity_kwh=preset["battery_capacity_kwh"],
        battery_initial_soc_kwh=preset["battery_initial_soc_kwh"],
        battery_max_discharge_kw=preset["battery_max_discharge_kw"],
        battery_max_charge_kw=preset["battery_max_charge_kw"],
    )

    mesh = simulate(
        copy.deepcopy(trucks),
        mode="mesh",
        grid_limit_kw=preset["grid_limit_kw"],
        battery_capacity_kwh=preset["battery_capacity_kwh"],
        battery_initial_soc_kwh=preset["battery_initial_soc_kwh"],
        battery_max_discharge_kw=preset["battery_max_discharge_kw"],
        battery_max_charge_kw=preset["battery_max_charge_kw"],
    )

    naive_score = build_scorecard(naive, preset["grid_limit_kw"])
    pulse_score = build_scorecard(pulse, preset["grid_limit_kw"])
    mesh_score = build_scorecard(mesh, preset["grid_limit_kw"])

    return {
        "scenario": name,
        "pulse_peak": pulse_score["peak_power_kw"],
        "pulse_overload": pulse_score["overload_steps"],
        "pulse_missed": pulse_score["missed_trucks"],
        "pulse_cost": pulse_score["energy_cost_eur"],
        "mesh_peak": mesh_score["peak_power_kw"],
        "mesh_overload": mesh_score["overload_steps"],
        "mesh_missed": mesh_score["missed_trucks"],
        "mesh_cost": mesh_score["energy_cost_eur"],
    }

def build_scenario_comparison():
    rows = []

    for name in SCENARIO_PRESETS.keys():
        result = run_scenario(name)
        rows.append(result)

    df = pd.DataFrame(rows)
    return df

def run_policy_comparison(
    trucks: list[Truck],
    grid_limit_kw: float,
    battery_capacity_kwh: float,
    battery_initial_soc_kwh: float,
    battery_max_discharge_kw: float,
    battery_max_charge_kw: float,
    stress_mode: str,
) -> pd.DataFrame:
    policy_modes = [
        "Balanced",
        "Conservative",
        "Throughput Max",
        "Battery Saver",
        "Deadline First",
    ]

    rows = []

    for policy_mode in policy_modes:
        result = simulate(
            copy.deepcopy(trucks),
            mode="mesh",
            grid_limit_kw=grid_limit_kw,
            battery_capacity_kwh=battery_capacity_kwh,
            battery_initial_soc_kwh=battery_initial_soc_kwh,
            battery_max_discharge_kw=battery_max_discharge_kw,
            battery_max_charge_kw=battery_max_charge_kw,
            stress_mode=stress_mode,
            agent_policy_mode=policy_mode,
        )

        score = build_scorecard(result, grid_limit_kw)
        battery_summary = build_battery_summary(result)

        rows.append({
            "Policy": policy_mode,
            "Peak Power (kW)": score["peak_power_kw"],
            "Overload Steps": score["overload_steps"],
            "Missed Trucks": score["missed_trucks"],
            "Completion Rate (%)": score["completion_rate_pct"],
            "Energy Cost (€)": score["energy_cost_eur"],
            "Energy Delivered (kWh)": score["energy_delivered_kwh"],
            "Battery Used (kWh)": score["battery_used_kwh"],
            "Final SOC (kWh)": battery_summary["final_soc_kwh"],
        })

    return pd.DataFrame(rows)

def apply_pulse_preset_values(preset: str):
    if preset == "Balanced":
        return {
            "weight_risk": 2.2,
            "weight_future_pressure": 25.0,
            "weight_price_long": 120.0,
            "weight_price_mid": 80.0,
            "weight_price_short": 30.0,
            "weight_battery_penalty_high": 25.0,
            "weight_battery_penalty_mid": 10.0,
        }

    elif preset == "Deadline First":
        return {
            "weight_risk": 3.5,
            "weight_future_pressure": 35.0,
            "weight_price_long": 80.0,
            "weight_price_mid": 50.0,
            "weight_price_short": 20.0,
            "weight_battery_penalty_high": 15.0,
            "weight_battery_penalty_mid": 5.0,
        }

    elif preset == "Battery Saver":
        return {
            "weight_risk": 2.0,
            "weight_future_pressure": 30.0,
            "weight_price_long": 100.0,
            "weight_price_mid": 70.0,
            "weight_price_short": 30.0,
            "weight_battery_penalty_high": 45.0,
            "weight_battery_penalty_mid": 25.0,
        }

    elif preset == "Cost Saver":
        return {
            "weight_risk": 1.8,
            "weight_future_pressure": 20.0,
            "weight_price_long": 180.0,
            "weight_price_mid": 120.0,
            "weight_price_short": 60.0,
            "weight_battery_penalty_high": 25.0,
            "weight_battery_penalty_mid": 10.0,
        }

    return {}

def build_event_timeline(pulse_result: dict, grid_limit_kw: float) -> pd.DataFrame:
    trace_df = pulse_result["trace_df"]
    site_rows = trace_df[trace_df["truck"] == "SITE_TOTAL"].copy()

    if site_rows.empty:
        return pd.DataFrame(columns=["time", "event", "details"])

    events = []

    prev_battery = 0.0
    prev_future_pressure = 0.0
    prev_effective_grid_limit = grid_limit_kw
    prev_top_truck = None

    for _, row in site_rows.iterrows():
        t = row["time"]
        battery = row["battery_discharge_kw"]
        future_pressure = row.get("future_pressure", 0.0)
        effective_grid_limit_kw = row.get("effective_grid_limit_kw", grid_limit_kw)
        stress_mode = row.get("stress_mode", "None")

        # Grid collapse
        if (
            stress_mode == "Grid Collapse"
            and effective_grid_limit_kw < prev_effective_grid_limit
        ):
            events.append(
                {
                    "time": t,
                    "event": "Grid collapse",
                    "details": f"Effective grid limit dropped to {effective_grid_limit_kw:.1f} kW.",
                }
            )

        # Battery engaged
        if battery > 0 and prev_battery == 0:
            events.append(
                {
                    "time": t,
                    "event": "Battery engaged",
                    "details": f"Battery started discharging at {battery:.1f} kW.",
                }
            )

        # Future pressure rising
        if future_pressure > 1.1 and prev_future_pressure <= 1.1:
            events.append(
                {
                    "time": t,
                    "event": "Future pressure rising",
                    "details": f"Future pressure reached {future_pressure:.2f}.",
                }
            )

        # Top prioritised truck at this timestep
        truck_rows = trace_df[
            (trace_df["time"] == t) &
            (trace_df["truck"] != "SITE_TOTAL")
        ].copy()

        if not truck_rows.empty:
            truck_rows = truck_rows.sort_values("allocated_kw", ascending=False)
            top = truck_rows.iloc[0]
            top_name = top["truck"]

            if top_name != prev_top_truck:
                events.append(
                    {
                        "time": t,
                        "event": "Priority shift",
                        "details": (
                            f"{top_name} became top priority "
                            f"(urgency {top['urgency']:.1f}, risk {top['deadline_risk']:.1f})."
                        ),
                    }
                )
                prev_top_truck = top_name

        prev_battery = battery
        prev_future_pressure = future_pressure
        prev_effective_grid_limit = effective_grid_limit_kw

    return pd.DataFrame(events)

def add_run_to_history(report_card: dict) -> None:
    st.session_state["run_history"].append(report_card.copy())

# =========================
# UI STATE VARIABLES
# =========================
if "grid_limit_kw" not in st.session_state:
    load_scenario_into_state(st.session_state.selected_scenario)

grid_limit_kw = st.session_state["grid_limit_kw"]
battery_capacity_kwh = st.session_state["battery_capacity_kwh"]
battery_initial_soc_kwh = st.session_state["battery_initial_soc_kwh"]
battery_max_discharge_kw = st.session_state["battery_max_discharge_kw"]
battery_max_charge_kw = st.session_state["battery_max_charge_kw"]


selected_scenario = st.session_state.selected_scenario
grid_limit_kw = st.session_state.grid_limit_kw
battery_capacity_kwh = st.session_state.battery_capacity_kwh
battery_initial_soc_kwh = st.session_state.battery_initial_soc_kwh
battery_max_charge_kw = st.session_state.battery_max_charge_kw

stress_mode = st.session_state.get("stress_mode", "None") 


# ============================================================
# SIDEBAR — SCENARIO CONTROLS
# ============================================================

with st.sidebar:
    st.header("Scenario")

    selected_scenario = st.selectbox(
        "Load preset",
        options=list(SCENARIO_PRESETS.keys()),
        index=list(SCENARIO_PRESETS.keys()).index(st.session_state.selected_scenario),
    )

    stress_mode = st.selectbox(
        "Stress event",
        options=list(STRESS_PRESETS.keys()),
        index=0,
    )

    p1, p2 = st.columns(2)
    with p1:
        if st.button("Load preset", width="stretch"):
            load_scenario_into_state(selected_scenario)
            st.rerun()
    with p2:
        if st.button("Reset to Normal", width="stretch"):
            load_scenario_into_state("Normal Depot")
            st.rerun()

    grid_limit_kw = st.slider(
        "Grid limit (kW)",
        200,
        1000,
        key="grid_limit_kw",
        step=50,
    )

    st.session_state["stress_mode"] = stress_mode

    st.markdown("### Agent Policy")

    agent_policy_mode = st.selectbox(
        "Agent mode",
        ["Balanced", "Conservative", "Throughput Max", "Battery Saver", "Deadline First"],
        key="agent_policy_mode",
    )
     

    st.subheader("Agent Control Toggles")

    tg1, tg2, tg3, tg4 = st.columns(4)
    tg1.metric("Fairness", "On" if st.session_state.get("toggle_fairness_active", True) else "Off")
    tg2.metric("Battery protection", "On" if st.session_state.get("toggle_battery_protection_active", True) else "Off")
    tg3.metric("Price sensitivity", "On" if st.session_state.get("toggle_price_sensitivity_active", True) else "Off")
    tg4.metric("Deadline rescue", "On" if st.session_state.get("toggle_deadline_rescue_active", True) else "Off")

    st.markdown("### Battery Buffer")

    battery_capacity_kwh = st.slider(
        "Battery capacity (kWh)",
        0,
        1000,
        key="battery_capacity_kwh",
        step=50,
    )

    if battery_capacity_kwh == 0:
        battery_initial_soc_kwh = 0
        battery_max_discharge_kw = 0
        st.session_state["battery_initial_soc_kwh"] = 0
        st.session_state["battery_max_discharge_kw"] = 0
        st.session_state["battery_max_charge_kw"] = 0

        st.number_input(
            "Initial battery SOC (kWh)",
            min_value=0,
            max_value=0,
            value=0,
            step=1,
            key="battery_initial_soc_kwh_display",
            disabled=True,
        )

        st.number_input(
            "Max discharge power (kW)",
            min_value=0,
            max_value=0,
            value=0,
            step=1,
            key="battery_max_discharge_kw_display",
            disabled=True,
        )
    else:
        battery_initial_soc_kwh = st.slider(
            "Initial battery SOC (kWh)",
            0,
            battery_capacity_kwh,
            key="battery_initial_soc_kwh",
            step=25,
        )

        battery_max_discharge_kw = st.slider(
            "Max discharge power (kW)",
            0,
            500,
            key="battery_max_discharge_kw",
            step=25,
        )

        battery_max_charge_kw = st.slider(
            "Max charge power (kW)",
            0,
            500,
            key="battery_max_charge_kw",
            step=25,
        )

    st.markdown("### Trucks")
    edited_rows = []

    for i, tr in enumerate(DEFAULT_TRUCKS):
        with st.expander(f"{tr.name}", expanded=False):
            default_name = st.session_state.get(f"name_{i}", tr.name)
            name = st.text_input(f"Name {i}", value=default_name, key=f"name_{i}")
            arrival = st.slider(f"Arrival {name}", 16.0, 23.5, key=f"arr_{i}", step=0.5)
            departure = st.slider(f"Departure {name}", 0.0, 10.0, key=f"dep_{i}", step=0.5)
            energy_needed = st.slider(f"Energy needed {name} (kWh)", 50, 600, key=f"eng_{i}", step=10)
            max_power = st.slider(f"Max power {name} (kW)", 50, 350, key=f"pow_{i}", step=10)

            safe_name = name.strip() if name.strip() else f"T{i+1}"

            edited_rows.append(
                Truck(
                    name=safe_name,
                    arrival=arrival,
                    departure=departure,
                    energy_needed=float(energy_needed),
                    max_power=float(max_power),
                )
            )

    trucks = edited_rows if edited_rows else copy.deepcopy(DEFAULT_TRUCKS)
    truck_names = [tr.name for tr in trucks]
    if len(truck_names) != len(set(truck_names)):
         st.error("Truck names must be unique. Please rename duplicate trucks.")
         st.stop()
     
    pending_preset = st.session_state.get("pending_weight_preset")

    if pending_preset:
         preset_values = apply_pulse_preset_values(pending_preset)
         for k, v in preset_values.items():
             st.session_state[k] = v
         st.session_state["pending_weight_preset"] = None   
   
    st.markdown("### Pulse Weight Tuning")

    st.slider(
         "Risk weight",
         min_value=0.5,
         max_value=5.0,
         value=st.session_state["weight_risk"],
         step=0.1,
         key="weight_risk",
    )

    st.slider(
         "Future pressure weight",
         min_value=0.0,
         max_value=60.0,
         value=st.session_state.weight_future_pressure,
         step=1.0,
         key="weight_future_pressure",
    )

    st.slider(
         "Price penalty (long horizon)",
         min_value=0.0,
         max_value=200.0,
         value=st.session_state.weight_price_long,
         step=5.0,
         key="weight_price_long",
    )

    st.slider(
         "Price penalty (mid horizon)",
         min_value=0.0,
         max_value=150.0,
         value=st.session_state.weight_price_mid,
         step=5.0,
         key="weight_price_mid",
    )

    st.slider(
         "Price penalty (short horizon)",
         min_value=0.0,
         max_value=100.0,
         value=st.session_state.weight_price_short,
         step=5.0,
         key="weight_price_short",
    )

    st.slider(
         "Battery penalty (high)",
         min_value=0.0,
         max_value=60.0,
         value=st.session_state.weight_battery_penalty_high,
         step=1.0,
         key="weight_battery_penalty_high",
    )

    st.slider(
         "Battery penalty (mid)",
         min_value=0.0,
         max_value=40.0,
         value=st.session_state.weight_battery_penalty_mid,
         step=1.0,
         key="weight_battery_penalty_mid",
    )

    st.markdown("### Pulse Presets")

    preset = st.selectbox(
         "Strategy profile",
         ["Balanced", "Deadline First", "Battery Saver", "Cost Saver"],
         key="pulse_strategy_profile",
    )

    if st.button("Apply preset", width="stretch"):
         st.session_state["pending_weight_preset"] = preset
         st.rerun()


# ============================================================
# STREAMLIT UI — TITLE
# ============================================================

st.markdown(f"""
<div class="pulse-card">
    <div class="pulse-title">Scenario Overview</div>
    <div class="pulse-big">{st.session_state.get('selected_scenario', 'Normal Depot')}</div>
    <div class="pulse-small">
        Stress: {st.session_state.get('stress_mode', 'None')} |
        Grid: {st.session_state.get('grid_limit_kw', 0):.0f} kW
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# RUN SIMULATIONS
# ============================================================

if "trucks" not in locals():
    trucks = copy.deepcopy(DEFAULT_TRUCKS)

naive_result = simulate(
    copy.deepcopy(trucks),
    mode="naive",
    grid_limit_kw=grid_limit_kw,
    battery_capacity_kwh=battery_capacity_kwh,
    battery_initial_soc_kwh=battery_initial_soc_kwh,
    battery_max_discharge_kw=battery_max_discharge_kw,
    battery_max_charge_kw=battery_max_charge_kw,
    stress_mode=stress_mode,
    agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
)

pulse_result = simulate(
    copy.deepcopy(trucks),
    mode="pulse",
    grid_limit_kw=grid_limit_kw,
    battery_capacity_kwh=battery_capacity_kwh,
    battery_initial_soc_kwh=battery_initial_soc_kwh,
    battery_max_discharge_kw=battery_max_discharge_kw,
    battery_max_charge_kw=battery_max_charge_kw,
    stress_mode=stress_mode,
)

mesh_result = simulate(
    copy.deepcopy(trucks),
    mode="mesh",
    grid_limit_kw=grid_limit_kw,
    battery_capacity_kwh=battery_capacity_kwh,
    battery_initial_soc_kwh=battery_initial_soc_kwh,
    battery_max_discharge_kw=battery_max_discharge_kw,
    battery_max_charge_kw=battery_max_charge_kw,
    stress_mode=stress_mode,
)

trace_df = naive_result["trace_df"]

mesh_latest_rows = get_latest_truck_rows(mesh_result)

mesh_site_rows = mesh_result["trace_df"][
    mesh_result["trace_df"]["truck"] == "SITE_TOTAL"
].copy()

if not mesh_site_rows.empty:
    mesh_latest_site = (
        mesh_site_rows.sort_values("time")
        .groupby("time", as_index=False)
        .last()
        .iloc[-1]
    )

    agent_system_state = {
        "grid_power_kw": float(mesh_latest_site.get("grid_power_kw", 0.0) or 0.0),
        "grid_limit_kw": float(grid_limit_kw),
        "battery_soc": float(mesh_latest_site.get("battery_soc_kwh", 0.0) or 0.0),
        "reserve_target": float(mesh_latest_site.get("reserve_target_kwh", 0.0) or 0.0),
        "active_trucks": mesh_latest_rows["truck"].tolist() if not mesh_latest_rows.empty else [],
    }

    agent_state = build_agent_state(mesh_latest_rows, agent_system_state)
    agent_decision = decide_agent_action(agent_state)
    agent_weight_profile = build_agent_weight_profile(
         agent_state,
         agent_decision,
         policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
         toggle_config=get_agent_toggle_config(),
         override_config=get_agent_override_config(),
    )
else:
    agent_state = {
        "alerts": [],
        "scarcity": 0.0,
        "battery_soc": 0.0,
        "reserve_target": 0.0,
        "starving_trucks": [],
        "active_trucks": [],
    }

    agent_decision = {
        "action": "hold",
        "target_trucks": [],
        "mesh_factor_multiplier": 1.0,
        "label": "No agent decision available",
    }

# ==============================
# 🟢 2A — laatste timestep pakken
# ==============================
latest_df = trace_df[trace_df["truck"] != "SITE_TOTAL"].copy()

# ==============================
# 🟢 2B — system_state maken
# ==============================
system_state = {
    "grid_power_kw": trace_df.iloc[-1]["grid_power_kw"] if "grid_power_kw" in trace_df.columns else 0,
    "grid_limit_kw": grid_limit_kw,
    "battery_soc": 0.5,  # later koppelen aan echte batterij
    "reserve_target": 0.2,
    "active_trucks": latest_df["truck"].tolist(),
}

# ==============================
# 🟢 2C — agent bouwen
# ==============================

# ============================================================
# EXECUTIVE SUMMARY
# ============================================================
naive_score = build_scorecard(naive_result, grid_limit_kw)
pulse_score = build_scorecard(pulse_result, grid_limit_kw)
mesh_score = build_scorecard(mesh_result, grid_limit_kw)
pulse_battery_summary = build_battery_summary(pulse_result)
mesh_battery_summary = build_battery_summary(mesh_result)

latest_site_row = pulse_result["trace_df"][
    pulse_result["trace_df"]["truck"] == "SITE_TOTAL"
].iloc[-1]

live_future_pressure = latest_site_row.get("future_pressure", 0.0)
live_reserve_target = latest_site_row.get("reserve_target_kwh", 0.0)
live_battery_soc = latest_site_row.get("battery_soc_kwh", 0.0)
live_effective_grid = latest_site_row.get("effective_grid_limit_kw", grid_limit_kw)

if mesh_score["missed_trucks"] == 0 and mesh_score["overload_steps"] == 0:
    live_state = "Stable orchestration"
    live_state_class = "status-green"
elif mesh_score["missed_trucks"] > 0 or mesh_score["overload_steps"] > 0:
    live_state = "Constrained operation"
    live_state_class = "status-red"
else:
    live_state = "Managed scarcity"
    live_state_class = "status-amber"

st.markdown(f"""
<div class="pulse-card">
    <div class="pulse-title">Control Room Live Status</div>
    <div class="pulse-big {live_state_class}">{live_state}</div>
    <div class="pulse-small">
        Scenario: {selected_scenario} &nbsp;|&nbsp;
        Stress: {stress_mode} &nbsp;|&nbsp;
        Effective grid: {live_effective_grid:.0f} kW &nbsp;|&nbsp;
        Battery SOC: {live_battery_soc:.1f} kWh &nbsp;|&nbsp;
        Reserve target: {live_reserve_target:.1f} kWh &nbsp;|&nbsp;
        Future pressure: {live_future_pressure:.2f}
    </div>
</div>
""", unsafe_allow_html=True)

system_verdict = build_system_verdict(
    naive_score,
    pulse_score,
    mesh_score,
    pulse_battery_summary,
    mesh_battery_summary,
)

verdict_level, verdict_text = build_pulse_verdict(
    naive_score,
    pulse_score,
    grid_limit_kw,
    pulse_result,
)

live_pressure = (
    latest_site_row["allocated_kw"] / grid_limit_kw
    if grid_limit_kw > 0 else 0.0
)

st.markdown("### Key KPIs")
peak_pressure, avg_pressure = compute_scarcity_pressure(pulse_result, grid_limit_kw)
k1, k2, k3, k4, k5 = st.columns(5)

k1.metric(
    "Peak reduction",
    f"{naive_score['peak_power_kw'] - pulse_score['peak_power_kw']:.1f} kW"
)

k2.metric(
    "Completion",
    f"{pulse_score['completion_rate_pct']:.1f}%"
)

k3.metric(
    "Cost reduction",
    f"€{naive_score['energy_cost_eur'] - pulse_score['energy_cost_eur']:.2f}"
)

k4.metric(
    "Battery shift",
    f"{pulse_battery_summary['total_charge_kwh'] + pulse_battery_summary['total_discharge_kwh']:.1f} kWh"
)

k5.metric(
    "Live scarcity",
    f"{peak_pressure:.2f}"
)

st.markdown("### Scenario Comparison")

scenario_df = build_scenario_comparison().copy()

scenario_df.columns = [
    "Scenario",
    "Pulse Peak",
    "Pulse Overload",
    "Pulse Missed",
    "Pulse Cost",
    "Mesh Peak",
    "Mesh Overload",
    "Mesh Missed",
    "Mesh Cost",
]

def highlight_scenario_row(row):
    styles = [""] * len(row)

    if row["Scenario"] == selected_scenario:
        styles = ["background-color: rgba(127,179,255,0.12); color: white; font-weight: 600;"] * len(row)

    return styles

styled_scenario_df = (
    scenario_df.style
    .apply(highlight_scenario_row, axis=1)
    .format({
        "Pulse Peak": "{:.1f}",
        "Pulse Cost": "€{:.2f}",
        "Mesh Peak": "{:.1f}",
        "Mesh Cost": "€{:.2f}",
    })
)

st.write(styled_scenario_df)


st.subheader("Operator Mode Panel")

operator_note = build_operator_recommendation(
         agent_state,
         agent_decision,
         agent_weight_profile,
    )

op1, op2, op3, op4 = st.columns(4)

op1.metric("Policy", st.session_state.get("agent_policy_mode", "Balanced"))
op2.metric("Action", agent_decision.get("action", "hold"))
op3.metric("Scarcity", f"{agent_state.get('scarcity', 0.0):.2f}")
op4.metric("Starving trucks", len(agent_state.get("starving_trucks", [])))

op5, op6, op7, op8 = st.columns(4)
op5.metric("Fairness", "On" if st.session_state.get("toggle_fairness_active", True) else "Off")
op6.metric("Battery protect", "On" if st.session_state.get("toggle_battery_protection_active", True) else "Off")
op7.metric("Price sensitivity", "On" if st.session_state.get("toggle_price_sensitivity_active", True) else "Off")
op8.metric("Deadline rescue", "On" if st.session_state.get("toggle_deadline_rescue_active", True) else "Off")

override_mode = st.session_state.get("agent_override_mode", "None")

if override_mode == "None":
    st.success("No active operator override.")
else:
    st.warning(f"Active operator override: {override_mode}")

if operator_note["level"] == "success":
         st.success(f"{operator_note['title']} — {operator_note['message']}")
elif operator_note["level"] == "warning":
         st.warning(f"{operator_note['title']} — {operator_note['message']}")
else:
         st.info(f"{operator_note['title']} — {operator_note['message']}")

st.caption(
         f"Boosts — Risk {agent_weight_profile.get('risk_boost', 1.0):.2f} | "
         f"Future {agent_weight_profile.get('future_boost', 1.0):.2f} | "
         f"Battery {agent_weight_profile.get('battery_penalty_boost', 1.0):.2f} | "
         f"Price {agent_weight_profile.get('price_penalty_boost', 1.0):.2f} | "
         f"Fairness {agent_weight_profile.get('fairness_boost', 1.0):.2f}"
    )   

st.subheader("Scenario Recorder")

case_name = st.text_input(
    "Case name",
    value=f"{selected_scenario} | {stress_mode} | {st.session_state.get('agent_policy_mode', 'Balanced')}",
    key="case_name_input",
)

rc1, rc2 = st.columns(2)

with rc1:
    if st.button("Save Current Case", use_container_width=True):
        save_current_case(
            case_name=case_name,
            selected_scenario=selected_scenario,
            stress_mode=stress_mode,
            grid_limit_kw=grid_limit_kw,
            battery_capacity_kwh=battery_capacity_kwh,
            battery_initial_soc_kwh=battery_initial_soc_kwh,
            battery_max_discharge_kw=battery_max_discharge_kw,
            battery_max_charge_kw=battery_max_charge_kw,
            trucks=trucks,
            agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
        )
        st.success("Current case saved.")
        st.rerun()

with rc2:
    if st.button("Clear Saved Cases", use_container_width=True):
        st.session_state["saved_cases"] = []
        st.rerun()

saved_cases = st.session_state.get("saved_cases", [])

if saved_cases:
    saved_cases_df = pd.DataFrame([
        {
            "Case Name": c["case_name"],
            "Saved At": c["saved_at"],
            "Scenario": c["selected_scenario"],
            "Stress": c["stress_mode"],
            "Policy": c["agent_policy_mode"],
            "Override": c["agent_override_mode"],
            "Grid": c["grid_limit_kw"],
        }
        for c in saved_cases
    ])

    st.dataframe(saved_cases_df, use_container_width=True)
else:
    st.write("No saved cases yet.")      

if saved_cases:
    case_options = [
        f"{i} — {c['case_name']} ({c['saved_at']})"
        for i, c in enumerate(saved_cases)
    ]

    selected_case_label = st.selectbox(
        "Load saved case",
        options=case_options,
        key="selected_saved_case_label",
    )

    selected_case_index = int(selected_case_label.split(" — ")[0])
    selected_case_payload = saved_cases[selected_case_index]

    lc1, lc2 = st.columns(2)

    with lc1:
        if st.button("Load Selected Case", use_container_width=True):
            load_saved_case(selected_case_payload)
            st.success("Saved case loaded.")
            st.rerun()

    with lc2:
        if st.button("Delete Selected Case", use_container_width=True):
            st.session_state["saved_cases"].pop(selected_case_index)
            st.rerun()      
            
if saved_cases:
    import json

    saved_cases_json = json.dumps(saved_cases, indent=2).encode("utf-8")

    st.download_button(
        label="Download Saved Cases JSON",
        data=saved_cases_json,
        file_name="saved_cases.json",
        mime="application/json",
    )            

st.subheader("Case Comparison")

saved_cases = st.session_state.get("saved_cases", [])

if len(saved_cases) >= 2:
    compare_options = [
        f"{i} — {c['case_name']} ({c['saved_at']})"
        for i, c in enumerate(saved_cases)
    ]

    cc1, cc2 = st.columns(2)

    with cc1:
        selected_case_a_label = st.selectbox(
            "Case A",
            options=compare_options,
            key="selected_case_a_label",
        )

    with cc2:
        selected_case_b_label = st.selectbox(
            "Case B",
            options=compare_options,
            index=1 if len(compare_options) > 1 else 0,
            key="selected_case_b_label",
        )

    idx_a = int(selected_case_a_label.split(" — ")[0])
    idx_b = int(selected_case_b_label.split(" — ")[0])

    case_a_payload = saved_cases[idx_a]
    case_b_payload = saved_cases[idx_b]

    if idx_a == idx_b:
        st.warning("Please choose two different cases.")
    else:
        case_a_result = run_saved_case(case_a_payload)
        case_b_result = run_saved_case(case_b_payload)

        case_comparison_df = build_case_comparison_df(case_a_result, case_b_result)

        st.markdown("### Case Power Comparison")

        case_power_fig = build_case_power_comparison_chart(
            case_a_result["result"],
            case_b_result["result"],
            case_a_result["case_name"],
            case_b_result["case_name"],
        )

        st.markdown("### Case Battery Comparison")

        case_battery_fig = build_case_battery_comparison_chart(
            case_a_result["result"],
            case_b_result["result"],
            case_a_result["case_name"],
            case_b_result["case_name"],
        )

        st.pyplot(case_battery_fig, use_container_width=True)

        st.pyplot(case_power_fig, use_container_width=True)

        st.dataframe(
            style_case_comparison(case_comparison_df),
            use_container_width=True,
        )

        comp_csv = case_comparison_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Case Comparison CSV",
            data=comp_csv,
            file_name="case_comparison.csv",
            mime="text/csv",
        )
else:
    st.write("Save at least two cases to compare them.")

if len(saved_cases) >= 2 and idx_a != idx_b:
    best_peak_row = case_comparison_df.loc[case_comparison_df["Peak Power (kW)"].idxmin()]
    best_cost_row = case_comparison_df.loc[case_comparison_df["Energy Cost (€)"].idxmin()]
    best_completion_row = case_comparison_df.loc[case_comparison_df["Completion Rate (%)"].idxmax()]

    st.markdown("### Comparison Winners")

    cw1, cw2, cw3 = st.columns(3)
    cw1.metric("Best Peak", best_peak_row["Case"])
    cw1.caption(f"{best_peak_row['Peak Power (kW)']:.1f} kW")

    cw2.metric("Best Cost", best_cost_row["Case"])
    cw2.caption(f"€{best_cost_row['Energy Cost (€)']:.2f}")

    cw3.metric("Best Completion", best_completion_row["Case"])
    cw3.caption(f"{best_completion_row['Completion Rate (%)']:.1f}%")    

st.subheader("Scenario Export Package")

st.caption(
    "Includes summary JSON, report card, event timeline, policy comparison, "
    "naive/pulse/mesh traces, operator event log, and saved cases summary."
)

st.subheader("Operator Override Timeline")

override_timeline_df = build_override_timeline_df(mesh_result)

if not override_timeline_df.empty:
    st.dataframe(
        style_override_timeline(override_timeline_df),
        use_container_width=True,
    )

    override_csv = override_timeline_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Override Timeline CSV",
        data=override_csv,
        file_name="operator_override_timeline.csv",
        mime="text/csv",
    )
else:
    st.write("No override timeline available.")

st.subheader("Override Changes")

override_changes_df = build_override_changes_df(override_timeline_df)

if not override_changes_df.empty:
    st.dataframe(override_changes_df, use_container_width=True)
else:
    st.write("No override changes detected.")    

st.subheader("Operator Interventions")

ib1, ib2, ib3, ib4, ib5 = st.columns(5)

with ib1:
    if st.button("Force Deadline Mode", use_container_width=True):
        st.session_state["agent_override_mode"] = "Force Deadline Mode"
        log_operator_event(
            event_type="override_set",
            override_mode="Force Deadline Mode",
            selected_scenario=selected_scenario,
            stress_mode=stress_mode,
            replay_time=st.session_state.get("replay_time"),
            agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
        )
        st.rerun()

with ib2:
    if st.button("Protect Battery Now", use_container_width=True):
        st.session_state["agent_override_mode"] = "Protect Battery Now"
        log_operator_event(
            event_type="override_set",
            override_mode="Protect Battery Now",
            selected_scenario=selected_scenario,
            stress_mode=stress_mode,
            replay_time=st.session_state.get("replay_time"),
            agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
        )
        st.rerun()

with ib3:
    if st.button("Boost Fairness", use_container_width=True):
        st.session_state["agent_override_mode"] = "Boost Fairness"
        log_operator_event(
            event_type="override_set",
            override_mode="Boost Fairness",
            selected_scenario=selected_scenario,
            stress_mode=stress_mode,
            replay_time=st.session_state.get("replay_time"),
            agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
        )
        st.rerun()

with ib4:
    if st.button("Economic Mode", use_container_width=True):
        st.session_state["agent_override_mode"] = "Economic Mode"
        log_operator_event(
            event_type="override_set",
            override_mode="Economic Mode",
            selected_scenario=selected_scenario,
            stress_mode=stress_mode,
            replay_time=st.session_state.get("replay_time"),
            agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
        )
        st.rerun()

with ib5:
    if st.button("Clear Override", use_container_width=True):
        st.session_state["agent_override_mode"] = "None"
        log_operator_event(
            event_type="override_cleared",
            override_mode="None",
            selected_scenario=selected_scenario,
            stress_mode=stress_mode,
            replay_time=st.session_state.get("replay_time"),
            agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
        )
        st.rerun()

st.subheader("Manual Intervention Event Log")

event_log = st.session_state.get("operator_event_log", [])

if event_log:
    event_log_df = pd.DataFrame(event_log)
    st.dataframe(event_log_df, use_container_width=True)

    event_log_csv = event_log_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Operator Event Log CSV",
        data=event_log_csv,
        file_name="operator_event_log.csv",
        mime="text/csv",
    )
else:
    st.write("No manual interventions logged yet.")

c1, c2 = st.columns(2)

with c1:
    if st.button("Clear Operator Event Log", use_container_width=True):
        st.session_state["operator_event_log"] = []
        st.rerun()

with c2:
    if st.button("Log Current State Snapshot", use_container_width=True):
        log_operator_event(
            event_type="snapshot",
            override_mode=st.session_state.get("agent_override_mode", "None"),
            selected_scenario=selected_scenario,
            stress_mode=stress_mode,
            replay_time=st.session_state.get("replay_time"),
            agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
        )
        st.rerun()    

st.subheader("Agent Policy Comparison")

policy_comparison_df = run_policy_comparison(
    trucks=trucks,
    grid_limit_kw=grid_limit_kw,
    battery_capacity_kwh=battery_capacity_kwh,
    battery_initial_soc_kwh=battery_initial_soc_kwh,
    battery_max_discharge_kw=battery_max_discharge_kw,
    battery_max_charge_kw=battery_max_charge_kw,
    stress_mode=stress_mode,
)

st.subheader("Policy Comparison Charts")

chart_metric = st.selectbox(
    "Select metric",
    [
        "Peak Power (kW)",
        "Overload Steps",
        "Missed Trucks",
        "Completion Rate (%)",
        "Energy Cost (€)",
        "Energy Delivered (kWh)",
        "Battery Used (kWh)",
        "Final SOC (kWh)",
    ],
    key="policy_chart_metric",
)

policy_chart_fig = build_policy_comparison_chart(policy_comparison_df, chart_metric)

if policy_chart_fig is not None:
    st.pyplot(policy_chart_fig, use_container_width=True)
else:
    st.write("No policy chart available.")

st.dataframe(
    style_policy_comparison(policy_comparison_df),
    use_container_width=True,
)

policy_csv = policy_comparison_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Policy Comparison CSV",
    data=policy_csv,
    file_name="agent_policy_comparison.csv",
    mime="text/csv",
)

best_peak_row = policy_comparison_df.loc[policy_comparison_df["Peak Power (kW)"].idxmin()]
best_cost_row = policy_comparison_df.loc[policy_comparison_df["Energy Cost (€)"].idxmin()]
best_completion_row = policy_comparison_df.loc[policy_comparison_df["Completion Rate (%)"].idxmax()]

st.markdown("### Policy Winners")

pw1, pw2, pw3 = st.columns(3)

pw1.metric("Best Peak Policy", best_peak_row["Policy"])
pw1.caption(f"{best_peak_row['Peak Power (kW)']:.1f} kW")

pw2.metric("Best Cost Policy", best_cost_row["Policy"])
pw2.caption(f"€{best_cost_row['Energy Cost (€)']:.2f}")

pw3.metric("Best Completion Policy", best_completion_row["Policy"])
pw3.caption(f"{best_completion_row['Completion Rate (%)']:.1f}%")

st.info(
    f"In this scenario, {best_peak_row['Policy']} gives the lowest peak "
    f"({best_peak_row['Peak Power (kW)']:.1f} kW), "
    f"{best_cost_row['Policy']} gives the lowest cost "
    f"(€{best_cost_row['Energy Cost (€)']:.2f}), "
    f"and {best_completion_row['Policy']} gives the highest completion "
    f"({best_completion_row['Completion Rate (%)']:.1f}%)."
)

st.subheader("Agent Policy")

p1, p2 = st.columns(2)
p1.metric("Policy mode", st.session_state.get("agent_policy_mode", "Balanced"))
p2.metric("Agent action", agent_decision.get("action", "hold"))

st.subheader("Agent Timeline")

agent_timeline_df = build_agent_timeline_df(mesh_result)

if not agent_timeline_df.empty:
    st.dataframe(
        style_agent_timeline(agent_timeline_df),
        use_container_width=True,
    )

    agent_timeline_csv = agent_timeline_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Agent Timeline CSV",
        data=agent_timeline_csv,
        file_name="agent_timeline.csv",
        mime="text/csv",
    )
else:
    st.write("No agent timeline available.")

    st.markdown("### Agent Control Toggles")

    st.toggle(
        "Fairness active",
        value=True,
        key="toggle_fairness_active",
    )

    st.toggle(
        "Battery protection active",
        value=True,
        key="toggle_battery_protection_active",
    )

    st.toggle(
        "Price sensitivity active",
        value=True,
        key="toggle_price_sensitivity_active",
    )

    st.toggle(
        "Deadline rescue active",
        value=True,
        key="toggle_deadline_rescue_active",
    )

st.subheader("Agent Action Changes")

agent_changes_df = build_agent_action_changes_df(agent_timeline_df)

if not agent_changes_df.empty:
    st.dataframe(agent_changes_df, use_container_width=True)
else:
    st.write("No agent action changes detected.")    

st.subheader("Truck Reasoning Panel")

truck_trace_df = mesh_result["trace_df"][
    mesh_result["trace_df"]["truck"] != "SITE_TOTAL"
].copy()

if not truck_trace_df.empty:
    truck_options = sorted(truck_trace_df["truck"].dropna().unique().tolist())

    selected_reason_truck = st.selectbox(
        "Select truck for reasoning",
        options=truck_options,
        key="selected_reason_truck",
    )

    selected_reason_time = st.selectbox(
        "Select timestep",
        options=sorted(truck_trace_df["time"].dropna().unique().tolist()),
        index=len(sorted(truck_trace_df["time"].dropna().unique().tolist())) - 1,
        key="selected_reason_time",
    )

    selected_rows = truck_trace_df[
        (truck_trace_df["truck"] == selected_reason_truck) &
        (truck_trace_df["time"] == selected_reason_time)
    ].copy()

    if not selected_rows.empty:
        truck_row = selected_rows.iloc[0]

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Allocated", f"{float(truck_row.get('allocated_kw', 0.0) or 0.0):.1f} kW")
        r2.metric("Urgency", f"{float(truck_row.get('urgency', 0.0) or 0.0):.1f}")
        r3.metric("Risk", f"{float(truck_row.get('deadline_risk', 0.0) or 0.0):.1f}")
        r4.metric("Score", f"{float(truck_row.get('dispatch_score', 0.0) or 0.0):.2f}")
        r5.metric("Wait", int(truck_row.get("wait_steps", 0) or 0))

        rr1, rr2, rr3, rr4 = st.columns(4)
        rr1.metric("Desired", f"{float(truck_row.get('desired_kw', 0.0) or 0.0):.1f} kW")
        rr2.metric("Requested", f"{float(truck_row.get('requested_kw', 0.0) or 0.0):.1f} kW")
        rr3.metric("Shortage", f"{float(truck_row.get('shortage_kw', 0.0) or 0.0):.1f} kW")
        rr4.metric("Skipped", "Yes" if bool(truck_row.get("skipped", False)) else "No")

        rb1, rb2, rb3, rb4, rb5 = st.columns(5)
        rb1.metric("Risk boost", f"{float(truck_row.get('risk_boost', 1.0) or 1.0):.2f}")
        rb2.metric("Future boost", f"{float(truck_row.get('future_boost', 1.0) or 1.0):.2f}")
        rb3.metric("Battery boost", f"{float(truck_row.get('battery_penalty_boost', 1.0) or 1.0):.2f}")
        rb4.metric("Price boost", f"{float(truck_row.get('price_penalty_boost', 1.0) or 1.0):.2f}")
        rb5.metric("Fairness boost", f"{float(truck_row.get('fairness_boost', 1.0) or 1.0):.2f}")

        st.info(build_truck_reasoning_text(truck_row))

        st.dataframe(
            pd.DataFrame([truck_row])[[
                "time",
                "truck",
                "assigned_charger",
                "allocated_kw",
                "urgency",
                "deadline_risk",
                "dispatch_score",
                "desired_kw",
                "requested_kw",
                "shortage_kw",
                "mesh_factor",
                "wait_steps",
                "skipped",
                "agent_action",
                "risk_boost",
                "future_boost",
                "battery_penalty_boost",
                "price_penalty_boost",
                "fairness_boost",
            ]],
            use_container_width=True,
        )
    else:
        st.write("No truck data available for this timestep.")
else:
    st.write("No truck reasoning data available.")


st.subheader("⚡ Pulse vs Naive Impact")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Peak reduction",
    f"{naive_score['peak_power_kw'] - pulse_score['peak_power_kw']:.1f} kW"
)

col2.metric(
    "Energy delivered",
    f"{pulse_score['energy_delivered_kwh']:.0f} kWh"
)

col3.metric(
    "Battery usage",
    f"{pulse_score['battery_used_kwh']:.0f} kWh"
)

st.subheader("Agent Weight Profile")

aw1, aw2, aw3, aw4, aw5 = st.columns(5)
aw1.metric("Risk boost", f"{agent_weight_profile['risk_boost']:.2f}")
aw2.metric("Future boost", f"{agent_weight_profile['future_boost']:.2f}")
aw3.metric("Battery penalty", f"{agent_weight_profile['battery_penalty_boost']:.2f}")
aw4.metric("Price penalty", f"{agent_weight_profile['price_penalty_boost']:.2f}")
aw5.metric("Fairness boost", f"{agent_weight_profile['fairness_boost']:.2f}")

st.caption(f"Policy: {agent_weight_profile.get('policy_mode', 'Balanced')}")

st.subheader("🤖 Agent Decision Panel")

a1, a2, a3 = st.columns(3)
a1.metric("Agent action", agent_decision["action"])
a2.metric("Scarcity", f"{agent_state['scarcity']:.2f}")
a3.metric("Starving trucks", len(agent_state["starving_trucks"]))

st.info(agent_decision["label"])

if agent_state["alerts"]:
    st.warning("Active alerts: " + ", ".join(agent_state["alerts"]))
else:
    st.success("No active alerts.")

st.subheader("Pulse Verdict")

if verdict_level == "success":
    st.success(verdict_text)
elif verdict_level == "warning":
    st.warning(verdict_text)
else:
    st.error(verdict_text)

st.subheader("Pulse AI Narrator")

events = build_pulse_narrator(pulse_result, grid_limit_kw)

if events:
    for e in events:
        st.write("•", e)
else:
    st.write("System operating within normal parameters.")    

st.subheader("Scarcity Pressure")

peak_pressure, avg_pressure = compute_scarcity_pressure(pulse_result, grid_limit_kw)

c1, c2 = st.columns(2)

c1.metric(
    "Peak scarcity pressure",
    f"{peak_pressure:.2f}"
)

c2.metric(
    "Average scarcity pressure",
    f"{avg_pressure:.2f}"
)

st.subheader("Pulse Event Timeline")

timeline_df = build_event_timeline(pulse_result, grid_limit_kw)

if not timeline_df.empty:
    st.dataframe(timeline_df, width="stretch")
else:
    st.write("No events recorded.")

if not timeline_df.empty:
    csv_data = timeline_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Event Timeline CSV",
        data=csv_data,
        file_name="pulse_event_timeline.csv",
        mime="text/csv",
    )    

# ============================================================
# VALIDATION METRICS PANEL
# ============================================================


st.markdown("### Executive Snapshot")

e1, e2, e3, e4 = st.columns(4)
e1.metric("Naive Peak", f"{naive_score['peak_power_kw']:.1f} kW")
e2.metric("Pulse Peak", f"{pulse_score['peak_power_kw']:.1f} kW")
e3.metric("Mesh Peak", f"{mesh_score['peak_power_kw']:.1f} kW")
e4.metric("Grid Limit", f"{grid_limit_kw:.1f} kW")



st.subheader("🤖 Agent Decision Panel")

# Alerts
st.markdown("### ⚠️ Alerts")
if agent_state["alerts"]:
    for alert in agent_state["alerts"]:
         if alert == "grid_near_limit":
             st.warning("Grid is near its limit.")
         elif alert == "battery_low":
             st.warning("Battery reserve is low.")
         elif alert == "truck_starvation":
             st.warning("One or more trucks are being starved.")
         else:
             st.info(alert)
else:
    st.success("No active alerts")

# Recommended actions
st.subheader("Agent Action")

st.info(agent_decision["label"])

st.write("Action:", agent_decision["action"])

if agent_decision.get("target_trucks"):
    st.write("Target trucks:", ", ".join(agent_decision["target_trucks"]))

st.write("Mesh factor multiplier:", agent_decision.get("mesh_factor_multiplier", 1.0))

critical_trucks = agent_state.get("starving_trucks", [])

if critical_trucks:
    st.warning("Critical trucks: " + ", ".join(critical_trucks))
else:
    st.success("No critical trucks right now.")

st.subheader("Validation Metrics")

validation = build_validation_summary(
    naive_score,
    pulse_score,
    pulse_result,
)

v1, v2, v3, v4, v5 = st.columns(5)

v1.metric("Peak reduction", f"{validation['peak_reduction_kw']:.1f} kW")
v2.metric("Overload reduction", validation["overload_reduction"])
v3.metric("Missed reduction", validation["missed_reduction"])
v4.metric("Cost reduction", f"€{validation['cost_reduction_eur']:.2f}")
v5.metric("Final battery SOC", f"{validation['final_battery_soc_kwh']:.1f} kWh")

if (
    validation["peak_reduction_kw"] > 0
    or validation["overload_reduction"] > 0
    or validation["missed_reduction"] > 0
):
    st.success(
        "Pulse outperformed naive dispatch in this scenario by reducing operational stress and improving allocation outcomes."
    )
else:
    st.warning(
        "Pulse did not materially outperform naive dispatch in this scenario. This scenario may need tuning or stronger constraints."
    )

st.subheader("Agent Action")

if agent_decision.get("action"):
    st.info(f"Action: {agent_decision['action']}")
    st.write(f"Label: {agent_decision.get('label', '-')}")
    st.write(f"Targets: {agent_decision.get('target_trucks', [])}")
else:
    st.write("No agent action.")

st.subheader("Scenario Report Card")

report_card = build_scenario_report_card(
    selected_scenario,
    stress_mode,
    naive_score,
    pulse_score,
    pulse_result,
)

st.subheader("Run History")

h1, h2 = st.columns(2)

with h1:
    if st.button("Add Current Run to History", width="stretch"):
        add_run_to_history(report_card)
        st.rerun()

with h2:
    if st.button("Clear Run History", width="stretch"):
        st.session_state["run_history"] = []
        st.rerun()

if st.session_state["run_history"]:
    history_df = pd.DataFrame(st.session_state["run_history"])
    st.dataframe(history_df, width="stretch")

    history_csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Run History CSV",
        data=history_csv,
        file_name="pulse_run_history.csv",
        mime="text/csv",
    )
else:
    st.write("No saved runs yet.")        

report_df = pd.DataFrame([report_card])
st.dataframe(report_df, width="stretch")

report_csv = report_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Scenario Report Card CSV",
    data=report_csv,
    file_name=f"pulse_report_card_{selected_scenario}_{stress_mode}.csv",
    mime="text/csv",
)

best_runs = build_best_run_summary(st.session_state.get("run_history", []))

if best_runs:
    st.subheader("Best Run Highlights")

    b1, b2, b3 = st.columns(3)

    b1.metric(
        "Best Peak Reduction",
        f"{best_runs['best_peak']['Peak Reduction (kW)']:.1f} kW"
    )
    b1.caption(
        f"{best_runs['best_peak']['Scenario']} / {best_runs['best_peak']['Stress Mode']}"
    )

    b2.metric(
        "Best Cost Reduction",
        f"€{best_runs['best_cost']['Cost Reduction (€)']:.2f}"
    )
    b2.caption(
        f"{best_runs['best_cost']['Scenario']} / {best_runs['best_cost']['Stress Mode']}"
    )

    b3.metric(
        "Best Overall Run",
        best_runs["best_overall"]["Verdict"]
    )
    b3.caption(
        f"{best_runs['best_overall']['Scenario']} / {best_runs['best_overall']['Stress Mode']}"
    )

# ============================================================
# PULSE REPLAY
# ============================================================

st.subheader("Pulse Replay")

trace_df = pulse_result["trace_df"]
times = sorted(trace_df["time"].unique())

min_time = float(min(times))
max_time = float(max(times))

# Zorg dat replay_time binnen het bereik blijft
if st.session_state.replay_time < min_time or st.session_state.replay_time > max_time:
    st.session_state.replay_time = min_time

# Controls
c1, c2, c3, c4 = st.columns([1, 1, 1, 3])

with c1:
    if st.button("▶ Play", use_container_width=True):
        st.session_state.replay_running = True

with c2:
    if st.button("⏹ Stop", use_container_width=True):
        st.session_state.replay_running = False

with c3:
    if st.button("↺ Reset", use_container_width=True):
        st.session_state.replay_running = False
        st.session_state.replay_time = min_time

with c4:
    replay_speed = st.slider(
        "Replay speed (seconds per step)",
        min_value=0.2,
        max_value=2.0,
        value=0.8,
        step=0.1,
    )

st.markdown("## ⚡ Pulse Energy Orchestration")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Peak reduction",
    f"{naive_score['peak_power_kw'] - pulse_score['peak_power_kw']:.1f} kW"
)

col2.metric(
    "Completion rate",
    f"{pulse_score['completion_rate_pct']:.1f}%"
)

col3.metric(
    "Energy delivered",
    f"{pulse_score['energy_delivered_kwh']:.0f} kWh"
)

col4.metric(
    "Battery usage",
    f"{pulse_score['battery_used_kwh']:.0f} kWh"
)

st.markdown("## ⚠️ Grid Stress Moment")

site_rows = pulse_result["trace_df"][
    pulse_result["trace_df"]["truck"] == "SITE_TOTAL"
].copy()

if not site_rows.empty:
    peak = site_rows.sort_values("grid_power_kw", ascending=False).iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Peak grid usage", f"{peak['grid_power_kw']:.1f} kW")
    c2.metric("Battery discharge", f"{peak['battery_discharge_kw']:.1f} kW")
    c3.metric("Active trucks", str(peak["active_trucks"]))

st.markdown("### 🧠 Pulse Thinking")

st.info(
    "Pulse prioritizes trucks based on deadline risk, urgency, and future system pressure. "
    "It dynamically uses battery capacity to avoid peak overload while ensuring delivery completion."
)

st.markdown(f"### Current replay time: {st.session_state.replay_time:.1f}h")

selected_time = st.slider(
    "Simulation time",
    min_value=min_time,
    max_value=max_time,
    value=float(st.session_state.replay_time),
    step=0.5,
)

st.session_state.replay_time = selected_time

# Snapshot for current replay time
snapshot_df, site_row = build_time_snapshot(
    pulse_result,
    st.session_state.replay_time,
)

# Snapshot metrics
if site_row is not None:
    s1, s2, s3 = st.columns(3)

    s1.metric(
        "Site power",
        f"{site_row['allocated_kw']:.1f} kW"
    )

    s2.metric(
        "Battery discharge",
        f"{site_row['battery_discharge_kw']:.1f} kW"
    )

    pressure = site_row["allocated_kw"] / grid_limit_kw if grid_limit_kw > 0 else 0.0

    s3.metric(
        "Scarcity pressure",
        f"{pressure:.2f}"
    )

st.subheader("Active Trucks at This Moment")

if snapshot_df is not None and not snapshot_df.empty:
    replay_df = snapshot_df.sort_values(
        ["deadline_risk", "urgency"],
        ascending=False
    )

    st.dataframe(
        replay_df[[
            "truck",
            "allocated_kw",
            "urgency",
            "deadline_risk",
            "remaining_kwh_after_step"
        ]],
        width="stretch"
    )
else:
    st.write("No trucks active at this moment.")
    

st.subheader("🧠 Why Pulse decided this")

latest_truck_rows = pulse_result["trace_df"][
    (pulse_result["trace_df"]["time"] == pulse_result["trace_df"]["time"].max()) &
    (pulse_result["trace_df"]["truck"] != "SITE_TOTAL")
].copy()

if not latest_truck_rows.empty:
    top_truck = latest_truck_rows.sort_values("dispatch_score", ascending=False).iloc[0]

    st.markdown(f"""
    **Top priority truck:** {top_truck['truck']}

    - Deadline risk: {top_truck['deadline_risk']}
    - Urgency: {top_truck['urgency']}
    - Dispatch score: {top_truck['dispatch_score']}
    - Remaining energy: {top_truck['remaining_kwh_after_step']} kWh
    """)

st.subheader("Pulse Replay Narrator")

if snapshot_df is not None and not snapshot_df.empty:
    top = snapshot_df.sort_values("allocated_kw", ascending=False).iloc[0]

    st.info(
        f"At {st.session_state.replay_time:.1f}h, Pulse prioritised {top['truck']} "
        f"(urgency {top['urgency']:.1f}, risk {top['deadline_risk']:.1f})."
    )
else:
    st.write("No active Pulse decision at this moment.")

st.subheader("📊 Pulse Insight")

total_energy = pulse_result["trace_df"]["allocated_kw"].sum() * STEP_HOURS

st.markdown(f"""
Pulse allocated **{total_energy:.1f} kWh** intelligently across trucks,
while respecting a grid limit of **{grid_limit_kw} kW**.

System avoided overload by dynamically using battery + priority scoring.
""")

st.subheader("⚠️ Grid stress moment")

site_rows = pulse_result["trace_df"][
    pulse_result["trace_df"]["truck"] == "SITE_TOTAL"
]

peak = site_rows.sort_values("grid_power_kw", ascending=False).iloc[0]

st.metric("Peak grid usage", f"{peak['grid_power_kw']:.1f} kW")
st.metric("Battery usage", f"{peak['battery_discharge_kw']:.1f} kW")

st.session_state.replay_time = selected_time

if st.session_state.replay_running:
    next_time = round(st.session_state.replay_time + 0.5, 1)

    if next_time > max_time:
        next_time = min_time

    time.sleep(replay_speed)
    st.session_state.replay_time = next_time
    st.rerun()

snapshot_df, site_row = build_time_snapshot(
    pulse_result,
    st.session_state.replay_time,
)

st.subheader("Current Priority Queue")
priority_df = build_priority_queue(pulse_result)

if priority_df is not None:
    st.dataframe(priority_df, width="stretch")
else:
    st.write("No active trucks.")

st.subheader("Charger Dispatch Table")

pulse_truck_rows = pulse_result["trace_df"][
    pulse_result["trace_df"]["truck"] != "SITE_TOTAL"
].copy()

latest_truck_time = pulse_truck_rows["time"].max()

latest_truck_rows = pulse_truck_rows[
    pulse_truck_rows["time"] == latest_truck_time
].copy()

if not latest_truck_rows.empty:
    charger_df = latest_truck_rows[[
        "truck",
        "assigned_charger",
        "allocated_kw",
        "dispatch_score",
    ]].copy()

    charger_df.columns = [
        "Truck",
        "Assigned Charger",
        "Allocated kW",
        "Dispatch Score",
    ]

    st.dataframe(charger_df, width="stretch")
else:
    st.write("No charger assignments available.")     

st.subheader("Mesh Negotiation Debug")

debug_time = st.session_state.get("replay_time", mesh_result["trace_df"]["time"].max())

latest_mesh_rows = mesh_result["trace_df"][
    (mesh_result["trace_df"]["time"] == debug_time) &
    (mesh_result["trace_df"]["truck"] != "SITE_TOTAL")
].copy()

if not latest_mesh_rows.empty:
    # Alleen relevante kolommen
    mesh_debug_df = latest_mesh_rows[[
        "truck",
        "assigned_charger",
        "desired_kw",
        "allocated_kw",
        "shortage_kw",
        "mesh_factor",
        "wait_steps",
        "skipped",
    ]].copy()

    mesh_debug_df.columns = [
        "Truck",
        "Assigned Charger",
        "Desired kW",
        "Allocated kW",
        "Shortage kW",
        "Mesh Factor",
        "Wait Steps",
        "Skipped",
    ]

    # Sorteer op druk / starvation
    mesh_debug_df = mesh_debug_df.sort_values(
        by=["Wait Steps", "Mesh Factor", "Desired kW"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    mesh_debug_df["Wait Steps"] = mesh_debug_df["Wait Steps"].fillna(0).astype(int)

    # Kernmetrics
    m1, m2, m3, m4 = st.columns(4)

    max_wait = int(mesh_debug_df["Wait Steps"].max()) if not mesh_debug_df.empty else 0
    max_factor = float(mesh_debug_df["Mesh Factor"].max()) if not mesh_debug_df.empty else 0.0
    total_shortage = float(mesh_debug_df["Shortage kW"].sum()) if not mesh_debug_df.empty else 0.0
    skipped_now = int(mesh_debug_df["Skipped"].fillna(False).sum()) if not mesh_debug_df.empty else 0

    st.caption(f"Debug time: {debug_time:.1f}h")

    m1.metric("Max wait steps", max_wait)
    m2.metric("Max mesh factor", f"{max_factor:.2f}")
    m3.metric("Total shortage", f"{total_shortage:.1f} kW")
    m4.metric("Skipped now", skipped_now)

    # Styling helper
    def highlight_wait(val):
        if val >= 3:
            return "background-color: #ff4d4f; color: white;"
        elif val >= 1:
            return "background-color: #faad14; color: black;"
        return ""

    def highlight_factor(val):
        if val >= 2.5:
            return "background-color: #cf1322; color: white;"
        elif val >= 1.5:
            return "background-color: #faad14; color: black;"
        return ""

    def highlight_shortage(val):
        if val >= 40:
            return "background-color: #ff4d4f; color: white;"
        elif val >= 10:
            return "background-color: #ffd666; color: black;"
        return ""

    styled_mesh_debug = (
        mesh_debug_df.style
        .applymap(highlight_wait, subset=["Wait Steps"])
        .applymap(highlight_factor, subset=["Mesh Factor"])
        .applymap(highlight_shortage, subset=["Shortage kW"])
        .format({
            "Desired kW": "{:.1f}",
            "Allocated kW": "{:.1f}",
            "Shortage kW": "{:.1f}",
            "Mesh Factor": "{:.2f}",
        })
    )

    st.write(styled_mesh_debug)

    # Korte narratieve samenvatting
    top_pressure_row = mesh_debug_df.iloc[0]

    charger_name = (
         top_pressure_row["Assigned Charger"]
         if pd.notna(top_pressure_row["Assigned Charger"]) and top_pressure_row["Assigned Charger"] != ""
         else "none"
    )

    st.info(
         f"Highest pressure now: {top_pressure_row['Truck']} — "
         f"wait {int(top_pressure_row['Wait Steps'])}, "
         f"mesh factor {top_pressure_row['Mesh Factor']:.2f}, "
         f"shortage {top_pressure_row['Shortage kW']:.1f} kW, "
         f"charger {charger_name}."
    )

else:
    st.write("No mesh negotiation data available.")   


st.subheader("Mesh Fairness Snapshot")

all_mesh_rows = mesh_result["trace_df"][
    mesh_result["trace_df"]["truck"] != "SITE_TOTAL"
].copy()

if not all_mesh_rows.empty:
    fairness_df = (
        all_mesh_rows.groupby("truck", as_index=False)
        .agg(
            max_wait_steps=("wait_steps", "max"),
            avg_mesh_factor=("mesh_factor", "mean"),
            avg_shortage_kw=("shortage_kw", "mean"),
            total_allocated_kw=("allocated_kw", "sum"),
        )
        .sort_values(by=["max_wait_steps", "avg_mesh_factor"], ascending=[False, False])
        .reset_index(drop=True)
    )

    fairness_df.columns = [
        "Truck",
        "Max Wait Steps",
        "Avg Mesh Factor",
        "Avg Shortage kW",
        "Total Allocated kW",
    ]

    st.dataframe(
        fairness_df.style.format({
            "Avg Mesh Factor": "{:.2f}",
            "Avg Shortage kW": "{:.1f}",
            "Total Allocated kW": "{:.1f}",
        }),
        use_container_width=True,
    )
else:
    st.write("No fairness data available.")       

st.subheader("Scorecards")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### Without Pulse")
    a, b, c = st.columns(3)
    a.metric("Peak power", f"{naive_score['peak_power_kw']} kW")
    b.metric("Overload steps", naive_score["overload_steps"])
    c.metric("Missed trucks", naive_score["missed_trucks"])

    d, e, f, g = st.columns(4)
    d.metric("Completed trucks", naive_score["completed_trucks"])
    e.metric("Completion rate", f"{naive_score['completion_rate_pct']}%")
    f.metric("Remaining energy", f"{naive_score['remaining_energy_kwh']} kWh")
    g.metric("Energy cost", f"€{naive_score['energy_cost_eur']}")

with col2:
    st.markdown("### With Pulse")
    a, b, c = st.columns(3)
    a.metric("Peak power", f"{pulse_score['peak_power_kw']} kW")
    b.metric("Overload steps", pulse_score["overload_steps"])
    c.metric("Missed trucks", pulse_score["missed_trucks"])

    d, e, f, g = st.columns(4)
    d.metric("Completed trucks", pulse_score["completed_trucks"])
    e.metric("Completion rate", f"{pulse_score['completion_rate_pct']}%")
    f.metric("Remaining energy", f"{pulse_score['remaining_energy_kwh']} kWh")
    g.metric("Energy cost", f"€{pulse_score['energy_cost_eur']}")

with col3:
    st.markdown("### With Mesh")
    a, b, c = st.columns(3)
    a.metric("Peak power", f"{mesh_score['peak_power_kw']} kW")
    b.metric("Overload steps", mesh_score["overload_steps"])
    c.metric("Missed trucks", mesh_score["missed_trucks"])

    d, e, f, g = st.columns(4)
    d.metric("Completed trucks", mesh_score["completed_trucks"])
    e.metric("Completion rate", f"{mesh_score['completion_rate_pct']}%")
    f.metric("Remaining energy", f"{mesh_score['remaining_energy_kwh']} kWh")
    g.metric("Energy cost", f"€{mesh_score['energy_cost_eur']}")    

st.subheader("Delta")
d1, d2, d3, d4, d5 = st.columns(5)
st.markdown("### Pulse vs Mesh")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Peak delta", f"{pulse_score['peak_power_kw'] - mesh_score['peak_power_kw']:.1f} kW")
m2.metric("Overload delta", pulse_score["overload_steps"] - mesh_score["overload_steps"])
m3.metric("Missed delta", pulse_score["missed_trucks"] - mesh_score["missed_trucks"])
m4.metric("Completion delta", f"{mesh_score['completion_rate_pct'] - pulse_score['completion_rate_pct']:.1f} pts")
m5.metric("Cost delta", f"€{pulse_score['energy_cost_eur'] - mesh_score['energy_cost_eur']:.2f}")

export_package_bytes = build_scenario_export_package(
    selected_scenario=selected_scenario,
    stress_mode=stress_mode,
    grid_limit_kw=grid_limit_kw,
    agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
    naive_score=naive_score,
    pulse_score=pulse_score,
    mesh_score=mesh_score,
    pulse_battery_summary=pulse_battery_summary,
    mesh_battery_summary=mesh_battery_summary,
    report_card=report_card,
    timeline_df=timeline_df,
    policy_comparison_df=policy_comparison_df,
    naive_result=naive_result,
    pulse_result=pulse_result,
    mesh_result=mesh_result,
    operator_event_log=st.session_state.get("operator_event_log", []),
    saved_cases=st.session_state.get("saved_cases", []),
)

executive_pdf_bytes = build_executive_pdf_bytes(
    selected_scenario=selected_scenario,
    stress_mode=stress_mode,
    grid_limit_kw=grid_limit_kw,
    agent_policy_mode=st.session_state.get("agent_policy_mode", "Balanced"),
    override_mode=st.session_state.get("agent_override_mode", "None"),
    naive_score=naive_score,
    pulse_score=pulse_score,
    mesh_score=mesh_score,
    report_card=report_card,
    pulse_result=pulse_result,
    mesh_result=mesh_result,
    policy_comparison_df=policy_comparison_df,
)

st.subheader("Pulse vs Mesh Comparison")

st.subheader("System Verdict")

v1, v2, v3, v4 = st.columns(4)

v1.metric("Pulse peak gain", f"{system_verdict['pulse_peak_gain_kw']:.1f} kW")
v2.metric("Mesh peak gain", f"{system_verdict['mesh_peak_gain_kw']:.1f} kW")
v3.metric("Pulse battery shift", f"{system_verdict['pulse_battery_shift_kwh']:.1f} kWh")
v4.metric("Mesh battery shift", f"{system_verdict['mesh_battery_shift_kwh']:.1f} kWh")

st.markdown(f"""
<div class="pulse-card">
    <div class="pulse-title">Executive Verdict</div>
    <div class="pulse-big">
        Peak reduction: {system_verdict['pulse_peak_gain_kw']:.1f}–{system_verdict['mesh_peak_gain_kw']:.1f} kW
    </div>
    <div class="pulse-small">
        Pulse battery shift: {system_verdict['pulse_battery_shift_kwh']:.1f} kWh |
        Mesh battery shift: {system_verdict['mesh_battery_shift_kwh']:.1f} kWh
    </div>
</div>
""", unsafe_allow_html=True)

st.download_button(
    label="Download Full Scenario Package (.zip)",
    data=export_package_bytes,
    file_name=f"scenario_package_{selected_scenario}_{stress_mode}.zip",
    mime="application/zip",
)

st.subheader("Executive PDF Export")

st.download_button(
    label="Download Executive PDF",
    data=executive_pdf_bytes,
    file_name=f"executive_summary_{selected_scenario}_{stress_mode}.pdf",
    mime="application/pdf",
)

st.markdown("## 📊 Visual Layer")

tab1, tab2, tab3, tab4 = st.tabs([
    "Power",
    "Battery",
    "Mesh",
    "Replay Snapshot",
])

with tab1:
    st.markdown("### Power Profile")
    fig = build_plot(naive_result, pulse_result, grid_limit_kw)
    st.pyplot(fig, use_container_width=True)

    st.markdown("### Pulse vs Mesh Site Power")
    pulse_vs_mesh_fig = build_pulse_vs_mesh_site_power_chart(
        pulse_result,
        mesh_result,
        grid_limit_kw,
    )
    st.pyplot(pulse_vs_mesh_fig, use_container_width=True)

with tab2:
    st.markdown("### Battery SOC")
    soc_fig = build_battery_soc_plot(pulse_result)
    st.pyplot(soc_fig, use_container_width=True)

    st.markdown("### Battery Trader Activity")
    battery_fig = build_battery_trader_plot(pulse_result)
    if battery_fig is not None:
        st.pyplot(battery_fig, use_container_width=True)
    else:
        st.write("No battery activity available.")

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Charge", f"{pulse_battery_summary['total_charge_kwh']:.1f} kWh")
    b2.metric("Discharge", f"{pulse_battery_summary['total_discharge_kwh']:.1f} kWh")
    b3.metric("Charge events", pulse_battery_summary["charge_events"])
    b4.metric("Final SOC", f"{pulse_battery_summary['final_soc_kwh']:.1f} kWh")

with tab3:
    st.markdown("### Mesh Truck Timeline")

    mesh_non_site_rows = mesh_result["trace_df"][
        mesh_result["trace_df"]["truck"] != "SITE_TOTAL"
    ].copy()

    available_mesh_trucks = sorted(
        mesh_non_site_rows["truck"].dropna().unique().tolist()
    )

    if available_mesh_trucks:
        selected_mesh_truck = st.selectbox(
            "Select truck",
            options=available_mesh_trucks,
            key="visual_selected_mesh_truck",
        )

        timeline_fig = build_mesh_truck_timeline_chart(
            mesh_result,
            selected_mesh_truck,
        )

        if timeline_fig is not None:
            st.pyplot(timeline_fig, use_container_width=True)

        truck_timeline_df = mesh_non_site_rows[
            mesh_non_site_rows["truck"] == selected_mesh_truck
        ][[
            "time",
            "assigned_charger",
            "desired_kw",
            "allocated_kw",
            "shortage_kw",
            "mesh_factor",
            "wait_steps",
        ]].copy()

        truck_timeline_df.columns = [
            "Time",
            "Assigned Charger",
            "Desired kW",
            "Allocated kW",
            "Shortage kW",
            "Mesh Factor",
            "Wait Steps",
        ]

        st.dataframe(
            truck_timeline_df.style.format({
                "Desired kW": "{:.1f}",
                "Allocated kW": "{:.1f}",
                "Shortage kW": "{:.1f}",
                "Mesh Factor": "{:.2f}",
            }),
            use_container_width=True,
        )
    else:
        st.write("No mesh truck data available.")

with tab4:
    st.markdown("### Replay Snapshot")

    snapshot_df, site_row = build_time_snapshot(
        pulse_result,
        st.session_state.replay_time,
    )

    if site_row is not None:
        r1, r2, r3 = st.columns(3)
        r1.metric("Site power", f"{site_row['allocated_kw']:.1f} kW")
        r2.metric("Battery discharge", f"{site_row['battery_discharge_kw']:.1f} kW")
        r3.metric(
            "Scarcity pressure",
            f"{(site_row['allocated_kw'] / grid_limit_kw) if grid_limit_kw > 0 else 0.0:.2f}"
        )

    if snapshot_df is not None and not snapshot_df.empty:
        st.dataframe(
            snapshot_df[[
                "truck",
                "allocated_kw",
                "urgency",
                "deadline_risk",
                "remaining_kwh_after_step",
            ]].sort_values(
                ["deadline_risk", "urgency"],
                ascending=False,
            ),
            use_container_width=True,
        )
    else:
        st.write("No trucks active at this moment.")

st.markdown("### Executive Readout")

verdict_lines = []

if system_verdict["mesh_peak_gain_kw"] > system_verdict["pulse_peak_gain_kw"]:
    verdict_lines.append("Mesh reduced peak load more aggressively than Pulse.")
elif system_verdict["mesh_peak_gain_kw"] < system_verdict["pulse_peak_gain_kw"]:
    verdict_lines.append("Pulse kept peak load lower than Mesh.")
else:
    verdict_lines.append("Pulse and Mesh achieved the same peak reduction.")

if system_verdict["mesh_completion_gain"] > system_verdict["pulse_completion_gain"]:
    verdict_lines.append("Mesh improved completion more than Pulse.")
elif system_verdict["mesh_completion_gain"] < system_verdict["pulse_completion_gain"]:
    verdict_lines.append("Pulse improved completion more than Mesh.")

if system_verdict["mesh_cost_gain_eur"] > system_verdict["pulse_cost_gain_eur"]:
    verdict_lines.append("Mesh delivered the stronger cost improvement.")
elif system_verdict["mesh_cost_gain_eur"] < system_verdict["pulse_cost_gain_eur"]:
    verdict_lines.append("Pulse delivered the stronger cost improvement.")

verdict_lines.append(
    f"Battery trading activity: Pulse shifted {system_verdict['pulse_battery_shift_kwh']:.1f} kWh, "
    f"Mesh shifted {system_verdict['mesh_battery_shift_kwh']:.1f} kWh."
)

st.info(" ".join(verdict_lines))




st.pyplot(pulse_vs_mesh_fig)

pulse_peak = max(pulse_result["site_power"]) if pulse_result["site_power"] else 0.0
mesh_peak = max(mesh_result["site_power"]) if mesh_result["site_power"] else 0.0

if mesh_peak < pulse_peak:
    st.success(
        f"Mesh reduced site peak power relative to Pulse ({mesh_peak:.1f} kW vs {pulse_peak:.1f} kW)."
    )
elif mesh_peak > pulse_peak:
    st.warning(
        f"Mesh produced a higher site peak than Pulse ({mesh_peak:.1f} kW vs {pulse_peak:.1f} kW)."
    )
else:
    st.info(
        f"Pulse and Mesh reached the same site peak ({mesh_peak:.1f} kW)."
    )


st.subheader("Mesh Starvation Watchlist")

mesh_non_site_rows = mesh_result["trace_df"][
    mesh_result["trace_df"]["truck"] != "SITE_TOTAL"
].copy()

if not mesh_non_site_rows.empty:
    starvation_df = (
        mesh_non_site_rows.groupby("truck", as_index=False)
        .agg(
            max_wait_steps=("wait_steps", "max"),
            avg_wait_steps=("wait_steps", "mean"),
            avg_shortage_kw=("shortage_kw", "mean"),
            max_shortage_kw=("shortage_kw", "max"),
            avg_mesh_factor=("mesh_factor", "mean"),
            max_mesh_factor=("mesh_factor", "max"),
            total_allocated_kw=("allocated_kw", "sum"),
        )
        .sort_values(
            by=["max_wait_steps", "max_shortage_kw", "max_mesh_factor"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )

    starvation_df.columns = [
        "Truck",
        "Max Wait Steps",
        "Avg Wait Steps",
        "Avg Shortage kW",
        "Max Shortage kW",
        "Avg Mesh Factor",
        "Max Mesh Factor",
        "Total Allocated kW",
    ]

    starvation_df["Max Wait Steps"] = starvation_df["Max Wait Steps"].fillna(0).astype(int)
    starvation_df["Avg Wait Steps"] = starvation_df["Avg Wait Steps"].fillna(0).round(2)

    def highlight_max_wait(val):
        if val >= 3:
            return "background-color: #ff4d4f; color: white;"
        elif val >= 1:
            return "background-color: #faad14; color: black;"
        return ""

    def highlight_shortage(val):
        if val >= 40:
            return "background-color: #ff4d4f; color: white;"
        elif val >= 10:
            return "background-color: #ffd666; color: black;"
        return ""

    def highlight_factor(val):
        if val >= 2.5:
            return "background-color: #cf1322; color: white;"
        elif val >= 1.5:
            return "background-color: #faad14; color: black;"
        return ""

    styled_starvation_df = (
        starvation_df.style
        .applymap(highlight_max_wait, subset=["Max Wait Steps"])
        .applymap(highlight_shortage, subset=["Avg Shortage kW", "Max Shortage kW"])
        .applymap(highlight_factor, subset=["Avg Mesh Factor", "Max Mesh Factor"])
        .format({
            "Avg Wait Steps": "{:.2f}",
            "Avg Shortage kW": "{:.1f}",
            "Max Shortage kW": "{:.1f}",
            "Avg Mesh Factor": "{:.2f}",
            "Max Mesh Factor": "{:.2f}",
            "Total Allocated kW": "{:.1f}",
        })
    )

    st.write(styled_starvation_df)

    worst_row = starvation_df.iloc[0]

    st.info(
        f"Most pressured truck: {worst_row['Truck']} — "
        f"max wait {int(worst_row['Max Wait Steps'])}, "
        f"max shortage {worst_row['Max Shortage kW']:.1f} kW, "
        f"max mesh factor {worst_row['Max Mesh Factor']:.2f}."
    )
else:
    st.write("No starvation data available.")

# -------------------------
# Basis scorecards
# -------------------------
comparison_rows = [
    {
        "Mode": "Pulse",
        "Peak Power (kW)": pulse_score["peak_power_kw"],
        "Overload Steps": pulse_score["overload_steps"],
        "Missed Trucks": pulse_score["missed_trucks"],
        "Completion Rate (%)": pulse_score["completion_rate_pct"],
        "Energy Cost (€)": pulse_score["energy_cost_eur"],
    },
    {
        "Mode": "Mesh",
        "Peak Power (kW)": mesh_score["peak_power_kw"],
        "Overload Steps": mesh_score["overload_steps"],
        "Missed Trucks": mesh_score["missed_trucks"],
        "Completion Rate (%)": mesh_score["completion_rate_pct"],
        "Energy Cost (€)": mesh_score["energy_cost_eur"],
    },
]

comparison_df = pd.DataFrame(comparison_rows)


# -------------------------
# Fairness / pressure metrics from mesh trace
# -------------------------
mesh_non_site = mesh_result["trace_df"][
    mesh_result["trace_df"]["truck"] != "SITE_TOTAL"
].copy()

if not mesh_non_site.empty:
    mesh_max_wait = int(mesh_non_site["wait_steps"].max()) if "wait_steps" in mesh_non_site.columns else 0
    mesh_avg_shortage = float(mesh_non_site["shortage_kw"].mean()) if "shortage_kw" in mesh_non_site.columns else 0.0
else:
    mesh_max_wait = 0
    mesh_avg_shortage = 0.0

pulse_non_site = pulse_result["trace_df"][
    pulse_result["trace_df"]["truck"] != "SITE_TOTAL"
].copy()

# Pulse heeft geen echte wait_steps / shortage, dus houden we dit leeg of 0
pulse_max_wait = 0
pulse_avg_shortage = 0.0

comparison_df["Max Wait Steps"] = [pulse_max_wait, mesh_max_wait]
comparison_df["Avg Shortage (kW)"] = [pulse_avg_shortage, round(mesh_avg_shortage, 1)]

# -------------------------
# KPI tiles
# -------------------------
c1, c2, c3, c4, c5, c6 = st.columns(6)

c1.metric(
    "Peak delta",
    f"{pulse_score['peak_power_kw'] - mesh_score['peak_power_kw']:.1f} kW"
)

c2.metric(
    "Missed delta",
    pulse_score["missed_trucks"] - mesh_score["missed_trucks"]
)

c3.metric(
    "Completion delta",
    f"{mesh_score['completion_rate_pct'] - pulse_score['completion_rate_pct']:.1f} pts"
)

c4.metric(
    "Cost delta",
    f"€{pulse_score['energy_cost_eur'] - mesh_score['energy_cost_eur']:.2f}"
)

c5.metric(
    "Mesh max wait",
    mesh_max_wait
)

c6.metric(
    "Mesh avg shortage",
    f"{mesh_avg_shortage:.1f} kW"
)

# -------------------------
# Styled comparison table
# -------------------------
def highlight_best(series):
    name = series.name
    vals = series.values

    styles = [""] * len(series)

    if name in ["Peak Power (kW)", "Overload Steps", "Missed Trucks", "Energy Cost (€)", "Max Wait Steps", "Avg Shortage (kW)"]:
        best_idx = series.astype(float).argmin()
        styles[best_idx] = "background-color: #52c41a; color: black;"
    elif name in ["Completion Rate (%)"]:
        best_idx = series.astype(float).argmax()
        styles[best_idx] = "background-color: #52c41a; color: black;"

    return styles

styled_comparison = (
    comparison_df.style
    .apply(highlight_best, subset=[
        "Peak Power (kW)",
        "Overload Steps",
        "Missed Trucks",
        "Completion Rate (%)",
        "Energy Cost (€)",
        "Max Wait Steps",
        "Avg Shortage (kW)",
    ])
    .format({
        "Peak Power (kW)": "{:.1f}",
        "Completion Rate (%)": "{:.1f}",
        "Energy Cost (€)": "{:.2f}",
        "Avg Shortage (kW)": "{:.1f}",
    })
)

st.write(styled_comparison)

# -------------------------
# Narrative verdict
# -------------------------
verdict_lines = []

if mesh_score["peak_power_kw"] < pulse_score["peak_power_kw"]:
    verdict_lines.append("Mesh reduced peak power relative to Pulse.")
elif mesh_score["peak_power_kw"] > pulse_score["peak_power_kw"]:
    verdict_lines.append("Pulse kept peak power lower than Mesh.")
else:
    verdict_lines.append("Pulse and Mesh achieved the same peak power.")

if mesh_score["missed_trucks"] < pulse_score["missed_trucks"]:
    verdict_lines.append("Mesh completed more truck departures.")
elif mesh_score["missed_trucks"] > pulse_score["missed_trucks"]:
    verdict_lines.append("Pulse completed more truck departures.")

if mesh_score["energy_cost_eur"] < pulse_score["energy_cost_eur"]:
    verdict_lines.append("Mesh achieved a lower energy cost.")
elif mesh_score["energy_cost_eur"] > pulse_score["energy_cost_eur"]:
    verdict_lines.append("Pulse achieved a lower energy cost.")

verdict_lines.append(
    f"Mesh fairness snapshot: max wait = {mesh_max_wait}, average shortage = {mesh_avg_shortage:.1f} kW."
)

st.info(" ".join(verdict_lines))

# ============================================================
# CONTROL ROOM STATUS
# ============================================================

if mesh_score["missed_trucks"] == 0 and mesh_score["overload_steps"] == 0:
    control_label = "Stable orchestration"
    control_class = "status-green"
elif mesh_score["missed_trucks"] > 0 or mesh_score["overload_steps"] > 0:
    control_label = "Constrained operation"
    control_class = "status-red"
else:
    control_label = "Managed scarcity"
    control_class = "status-amber"

st.markdown(f"""
<div class="pulse-card">
    <div class="pulse-title">Live State</div>
    <div class="pulse-big {control_class}">{control_label}</div>
    <div class="pulse-small">
        Pulse and Mesh are coordinating charger access, battery usage, and truck priority under real-time constraints.
    </div>
</div>
""", unsafe_allow_html=True)

status_level, status_text = build_control_room_status(
    pulse_result,
    grid_limit_kw,
)

st.subheader("Active Trucks at This Moment")

if snapshot_df is not None and not snapshot_df.empty:

    df = snapshot_df.sort_values(
        ["deadline_risk", "urgency"],
        ascending=False
    )

    st.dataframe(
        df[[
            "truck",
            "allocated_kw",
            "urgency",
            "deadline_risk",
            "remaining_kwh_after_step"
        ]],
        width="stretch"
    )

else:
    st.write("No trucks active at this moment.")

st.subheader("Pulse Replay Narrator")

if snapshot_df is not None and not snapshot_df.empty:

    top = snapshot_df.sort_values(
        "allocated_kw",
        ascending=False
    ).iloc[0]

    st.info(
        f"At {st.session_state.replay_time:.1f}, Pulse prioritised {top['truck']} "
        f"(urgency {top['urgency']:.1f}, risk {top['deadline_risk']:.1f})."
    )    

if stress_mode != "None":
    stress = STRESS_PRESETS[stress_mode]
    if stress_mode == "Grid Collapse":
        st.error(
            f"Stress event active: Grid Collapse at {stress['event_time']:.1f}h "
            f"→ grid limit drops to {stress['collapsed_grid_limit_kw']} kW."
        )
# ============================================================
# SYSTEM STATUS
# ============================================================

st.subheader("Active Pulse Weights")

w1, w2, w3, w4 = st.columns(4)
w1.metric("Risk weight", f"{st.session_state.weight_risk:.1f}")
w2.metric("Future pressure", f"{st.session_state.weight_future_pressure:.1f}")
w3.metric("Price penalty long", f"{st.session_state.weight_price_long:.0f}")
w4.metric("Battery penalty high", f"{st.session_state.weight_battery_penalty_high:.0f}")


st.subheader("System Status")

battery_used_peak = max(pulse_result["battery_power"]) if pulse_result["battery_power"] else 0.0
battery_final_soc = pulse_result["battery_soc_trace"][-1] if pulse_result["battery_soc_trace"] else 0.0
peak_scarcity_pressure, avg_scarcity_pressure = compute_scarcity_pressure(
    pulse_result,
    grid_limit_kw,
)

latest_site_row = pulse_result["trace_df"][pulse_result["trace_df"]["truck"] == "SITE_TOTAL"].iloc[-1]
latest_future_pressure = latest_site_row["future_pressure"]
latest_reserve_target = latest_site_row["reserve_target_kwh"]

latest_site_row = pulse_result["trace_df"][pulse_result["trace_df"]["truck"] == "SITE_TOTAL"].iloc[-1]
effective_grid_limit_now = latest_site_row["effective_grid_limit_kw"]

st.metric("Effective grid limit now", f"{effective_grid_limit_now:.1f} kW")

s1, s2, s3, s4, s5, s6 = st.columns(6)
s1.metric("Grid limit", f"{grid_limit_kw} kW")
s2.metric("Peak battery discharge", f"{battery_used_peak:.1f} kW")
s3.metric("Final battery SOC", f"{battery_final_soc:.1f} kWh")
s4.metric("Future pressure", f"{latest_future_pressure:.2f}")
s5.metric("Reserve target", f"{latest_reserve_target:.1f} kWh")
s6.metric("Cost reduction", f"€{naive_score['energy_cost_eur'] - pulse_score['energy_cost_eur']:.2f}")

if peak_scarcity_pressure < 0.8:
    st.success("System state: relaxed")
elif peak_scarcity_pressure < 1.0:
    st.warning("System state: near constraint")
else:
    st.error("System state: scarce / constrained")
    

# ============================================================
# PULSE DECISION ENGINE
# ============================================================

st.subheader("Pulse Decision Engine")

decision_rows = build_pulse_decisions(pulse_result, grid_limit_kw)

if decision_rows:
    decision_df = pd.DataFrame(decision_rows)
    st.write(style_decision_table(decision_df))
else:
    st.write("No Pulse decisions available.")
st.subheader("Pulse Decision Radar")

latest_site_row = pulse_result["trace_df"][
    pulse_result["trace_df"]["truck"] == "SITE_TOTAL"
].iloc[-1]

latest_time = latest_site_row["time"]
latest_future_pressure = latest_site_row["future_pressure"]
latest_price = latest_site_row["energy_price_eur_per_kwh"]
latest_soc = latest_site_row["battery_soc_kwh"]
latest_reserve_target = latest_site_row["reserve_target_kwh"]

active_names = []
if isinstance(latest_site_row["active_trucks"], str) and latest_site_row["active_trucks"]:
    active_names = [x.strip() for x in latest_site_row["active_trucks"].split(",") if x.strip()]

active_trucks_for_radar = [
    tr for tr in pulse_result["final_trucks"]
    if tr.name in active_names
]

radar_rows = []
for tr in active_trucks_for_radar:
    radar_rows.append(
        dispatch_score_components(
            tr,
            latest_time,
            latest_future_pressure,
            latest_price,
            latest_soc,
            latest_reserve_target,
            dynamic_weights=agent_weight_profile,
        )
    )

if radar_rows:
    radar_df = pd.DataFrame(radar_rows).sort_values("dispatch_score", ascending=False)
    st.dataframe(
    radar_df[[
        "truck",
        "urgency_component",
        "risk_component",
        "future_component",
        "price_penalty",
        "battery_penalty",
        "risk_boost",
        "future_boost",
        "dispatch_score",
    ]],
    use_container_width=True,
)
else:
    st.write("No active decision components available.")
if radar_rows and len(radar_rows) >= 2:
    top_two_rows = radar_df.head(2).to_dict(orient="records")

    st.markdown("### Top 2 Truck Comparison Radar")
    comparison_fig = build_dispatch_radar_comparison_chart(top_two_rows)

    if comparison_fig is not None:
        st.pyplot(comparison_fig)

    comparison_text = build_radar_comparison_explanation(top_two_rows)
    st.info(comparison_text)
        

# ============================================================
# DECISION PANELS
# ============================================================

st.subheader("Pulse Decision")
verdict_level, verdict_text = build_pulse_verdict(
    naive_score,
    pulse_score,
    grid_limit_kw,
    pulse_result,
)

st.subheader("Current Decision")
decision_text = build_current_decision_text(pulse_result, grid_limit_kw)
st.success(decision_text)

st.subheader("What Pulse Is Doing Right Now")
for line in build_live_explanation(pulse_result, grid_limit_kw):
    st.info(line)



# ============================================================
# SYSTEM PLOTS
# ============================================================

st.markdown("""
<div class="pulse-card">
    <div class="pulse-title">Visual Layer</div>
    <div class="pulse-small">
        Power flow, scarcity, battery activity, and decision traces over time.
    </div>
</div>
""", unsafe_allow_html=True)

st.subheader("Scarcity Timeline")

fig2 = build_scarcity_plot(pulse_result, grid_limit_kw)
st.pyplot(fig2, use_container_width=True)

st.subheader("Scarcity Timeline")
scarcity_timeline_df = build_scarcity_timeline_df(pulse_result, grid_limit_kw)

if not scarcity_timeline_df.empty:
    st.write(style_scarcity_timeline(scarcity_timeline_df.tail(10)))
else:
    st.write("No scarcity timeline available.")

# ============================================================
# SCARCITY HEATMAP
# ============================================================

st.subheader("Scarcity Heatmap")

heatmap_html = build_scarcity_heatmap_html(pulse_result, grid_limit_kw)
components.html(heatmap_html, height=140)    


# ============================================================
# TRUCK SUMMARY
# ============================================================

st.subheader("Final Truck Summary")

summary_rows = []
for tr in pulse_result["final_trucks"]:
    summary_rows.append(
        {
            "Truck": tr.name,
            "Arrival": tr.arrival,
            "Departure": tr.departure,
            "Remaining energy after Pulse (kWh)": round(tr.energy_needed, 1),
        }
    )

st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)


# ============================================================
# TRACE TABLES
# ============================================================

st.subheader("Diagnostics & Trace")

with st.expander("Pulse Trace"):
    st.dataframe(pulse_result["trace_df"], use_container_width=True)

with st.expander("Mesh Trace"):
    st.dataframe(mesh_result["trace_df"], use_container_width=True)

with st.expander("Naive Trace"):
    st.dataframe(naive_result["trace_df"], use_container_width=True)

pulse_trace_csv = pulse_result["trace_df"].to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Pulse Trace CSV",
    data=pulse_trace_csv,
    file_name="pulse_trace.csv",
    mime="text/csv",
)    

mesh_trace_csv = mesh_result["trace_df"].to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Mesh Trace CSV",
    data=mesh_trace_csv,
    file_name="mesh_trace.csv",
    mime="text/csv",
)

naive_trace_csv = naive_result["trace_df"].to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Naive Trace CSV",
    data=naive_trace_csv,
    file_name="naive_trace.csv",
    mime="text/csv",
)
