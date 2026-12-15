"""
Supply chain cost optimisation with OR-Tools MathOpt.

Three models of a supplier -> factory -> customer network, each minimising
total cost (materials, production and shipping):
  Model 1: per-unit shipping costs (linear program)
  Model 2: fixed per-route shipping costs (mixed-integer program)
  Model 3: per-unit shipping with tiered supplier volume rebates (linear program)
Reads supply_chain_data.xlsx from the current directory.
"""

import pandas as pd
import numpy as np
from ortools.math_opt.python import mathopt

# ─────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────
xl = pd.read_excel("supply_chain_data.xlsx", sheet_name=None)

def load(sheet, index_col=0):
    df = xl[sheet].set_index(xl[sheet].columns[0])
    df.index.name = index_col
    return df

stock    = load("Supplier stock")        # supplier x material -> units available
costs    = load("Raw material costs")    # supplier x material -> cost per unit
rebates  = load("Supplier rebates")      # material x threshold -> rebate rate
shipping_sm = load("Raw material shipping")  # supplier x factory -> shipping cost per unit
req      = load("Product requirements") # product x material -> units needed per product
cap      = load("Production capacity")  # product x factory -> max units producible
prod_cost= load("Production cost")      # product x factory -> cost per unit produced
demand   = load("Customer demand")      # product x customer -> units demanded
shipping_fc= load("Shipping costs")     # factory x customer -> shipping cost per unit

suppliers = list(stock.index)
materials = list(stock.columns)
factories = list(cap.columns)
products  = list(cap.index)
customers = list(demand.columns)

# Helper: None if NaN
def val(df, r, c):
    try:
        v = df.loc[r, c]
        return None if pd.isna(v) else float(v)
    except KeyError:
        return None


# ══════════════════════════════════════════════════════════
# MODEL 1 – Per-unit shipping costs
# ══════════════════════════════════════════════════════════
print("=" * 60)
print("MODEL 1 – Supply chain LP (per-unit shipping)")
print("=" * 60)

# ── Decision variables ────────────────────────────────
# x[s,m,f]  : units of material m ordered from supplier s to factory f
# y[p,f]    : units of product p produced at factory f
# z[p,f,c]  : units of product p shipped from factory f to customer c

model_a = mathopt.Model(name="supply_chain_A")

x, y, z = {}, {}, {}

for s in suppliers:
    for m in materials:
        for f in factories:
            if val(stock, s, m) is not None and val(costs, s, m) is not None:
                # x[s,m,f] >= 0, bounded by supplier stock
                x[s, m, f] = model_a.add_variable(
                    lb=0.0, ub=val(stock, s, m), name=f"x_{s}_{m}_{f}"
                )

for p in products:
    for f in factories:
        if val(cap, p, f) is not None:
            # y[p,f] >= 0, bounded by factory production capacity
            y[p, f] = model_a.add_variable(
                lb=0.0, ub=val(cap, p, f), name=f"y_{p}_{f}"
            )

for p in products:
    for f in factories:
        for c in customers:
            if val(demand, p, c) is not None and val(cap, p, f) is not None:
                # z[p,f,c] >= 0
                z[p, f, c] = model_a.add_variable(
                    lb=0.0, name=f"z_{p}_{f}_{c}"
                )

# ── Constraints ───────────────────────────────────────

# C1: Supplier stock – total ordered of material m from supplier s across all factories
#     must not exceed supplier's stock
for s in suppliers:
    for m in materials:
        if val(stock, s, m) is not None:
            model_a.add_linear_constraint(
                sum(x[s, m, f] for f in factories if (s, m, f) in x)
                <= val(stock, s, m),
                name=f"stock_{s}_{m}"
            )

# C2: Material availability – material consumed in production at factory f
#     must not exceed total material m received at factory f from all suppliers
for f in factories:
    for m in materials:
        total_received = sum(x[s, m, f] for s in suppliers if (s, m, f) in x)
        total_used = sum(
            val(req, p, m) * y[p, f]
            for p in products
            if val(req, p, m) is not None and (p, f) in y
        )
        if total_used:
            model_a.add_linear_constraint(
                total_used <= total_received,
                name=f"material_avail_{f}_{m}"
            )

# C3: Customer demand – total shipped of product p to customer c across all factories
#     must meet demand exactly
for p in products:
    for c in customers:
        if val(demand, p, c) is not None:
            shipped = sum(z[p, f, c] for f in factories if (p, f, c) in z)
            model_a.add_linear_constraint(
                shipped == val(demand, p, c),
                name=f"demand_{p}_{c}"
            )

# C4: Production balance – units shipped of product p from factory f across all customers
#     must not exceed units produced at factory f
for p in products:
    for f in factories:
        if (p, f) in y:
            shipped_out = sum(z[p, f, c] for c in customers if (p, f, c) in z)
            model_a.add_linear_constraint(
                shipped_out <= y[p, f],
                name=f"prod_balance_{p}_{f}"
            )

# ── Objective – minimise total cost ───────────────────
# Cost = raw material cost + supplier -> factory shipping + production + factory->customer shipping

mat_cost = sum(
    val(costs, s, m) * x[s, m, f]
    for (s, m, f) in x
)
ship_sm_cost = sum(
    val(shipping_sm, s, f) * x[s, m, f]
    for (s, m, f) in x
)
prod_cost_expr = sum(
    val(prod_cost, p, f) * y[p, f]
    for (p, f) in y
    if val(prod_cost, p, f) is not None
)
ship_fc_cost = sum(
    val(shipping_fc, f, c) * z[p, f, c]
    for (p, f, c) in z
)

model_a.minimize(mat_cost + ship_sm_cost + prod_cost_expr + ship_fc_cost)

result_a = mathopt.solve(model_a, mathopt.SolverType.GLOP)

print(f"\nSolver status: {result_a.termination.reason}")
print(f"\nModel 1 – Total minimum cost: £{result_a.objective_value():,.2f}")

# ── Detailed output ───────────────────────────────────
print("\n--- Material ordered per factory from each supplier ---")
total_mat_cost = 0
for f in factories:
    for s in suppliers:
        for m in materials:
            if (s, m, f) in x:
                qty = result_a.variable_values()[x[s, m, f]]
                if qty > 1e-6:
                    c = (val(costs, s, m) + val(shipping_sm, s, f)) * qty
                    total_mat_cost += c
                    print(f"  {f} ← {s} | {m}: {qty:.2f} units | cost (material+shipping): £{c:.2f}")
print(f"  Subtotal material + inbound shipping: £{total_mat_cost:.2f}")

print("\n--- Units produced per factory ---")
total_prod_cost_val = 0
for p in products:
    for f in factories:
        if (p, f) in y:
            qty = result_a.variable_values()[y[p, f]]
            if qty > 1e-6:
                c = val(prod_cost, p, f) * qty
                total_prod_cost_val += c
                print(f"  {f} | {p}: {qty:.2f} units | production cost: £{c:.2f}")
print(f"  Subtotal production: £{total_prod_cost_val:.2f}")

print("\n--- Products shipped from factory to customer ---")
total_ship_cost = 0
for p in products:
    for f in factories:
        for c in customers:
            if (p, f, c) in z:
                qty = result_a.variable_values()[z[p, f, c]]
                if qty > 1e-6:
                    sc = val(shipping_fc, f, c) * qty
                    total_ship_cost += sc
                    print(f"  {f} -> {c} | {p}: {qty:.2f} units | shipping cost: £{sc:.2f}")
print(f"  Subtotal outbound shipping: £{total_ship_cost:.2f}")


# ══════════════════════════════════════════════════════════
# MODEL 2 – Fixed (aggregate) shipping costs
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 2 – Aggregate (fixed) shipping costs")
print("=" * 60)

# Big-M constant (large enough to be non-binding)
BIG_M = 10000

model_b = mathopt.Model(name="supply_chain_B")

# Reuse continuous variables x, y, z (re-create for model_b)
xb, yb, zb = {}, {}, {}
for s in suppliers:
    for m in materials:
        for f in factories:
            if val(stock, s, m) is not None and val(costs, s, m) is not None:
                xb[s, m, f] = model_b.add_variable(lb=0.0, ub=val(stock, s, m), name=f"x_{s}_{m}_{f}")

for p in products:
    for f in factories:
        if val(cap, p, f) is not None:
            yb[p, f] = model_b.add_variable(lb=0.0, ub=val(cap, p, f), name=f"y_{p}_{f}")

for p in products:
    for f in factories:
        for c in customers:
            if val(demand, p, c) is not None and val(cap, p, f) is not None:
                zb[p, f, c] = model_b.add_variable(lb=0.0, name=f"z_{p}_{f}_{c}")

# ── Binary route indicator variables ───────────────────────
# use_sm[s,f]: 1 if any material is shipped from supplier s to factory f (fixed shipping cost once)
# use_fc[f,c]: 1 if any product is shipped from factory f to customer c (fixed shipping cost once)

use_sm, use_fc = {}, {}
for s in suppliers:
    for f in factories:
        if any((s, m, f) in xb for m in materials):
            use_sm[s, f] = model_b.add_binary_variable(name=f"useSM_{s}_{f}")

for f in factories:
    for c in customers:
        if any((p, f, c) in zb for p in products):
            use_fc[f, c] = model_b.add_binary_variable(name=f"useFC_{f}_{c}")

# Same structural constraints as Model 1
for s in suppliers:
    for m in materials:
        if val(stock, s, m) is not None:
            model_b.add_linear_constraint(
                sum(xb[s, m, f] for f in factories if (s, m, f) in xb) <= val(stock, s, m)
            )

for f in factories:
    for m in materials:
        total_received = sum(xb[s, m, f] for s in suppliers if (s, m, f) in xb)
        total_used = sum(
            val(req, p, m) * yb[p, f]
            for p in products
            if val(req, p, m) is not None and (p, f) in yb
        )
        if total_used:
            model_b.add_linear_constraint(total_used <= total_received)

for p in products:
    for c in customers:
        if val(demand, p, c) is not None:
            shipped = sum(zb[p, f, c] for f in factories if (p, f, c) in zb)
            model_b.add_linear_constraint(shipped == val(demand, p, c))

for p in products:
    for f in factories:
        if (p, f) in yb:
            shipped_out = sum(zb[p, f, c] for c in customers if (p, f, c) in zb)
            model_b.add_linear_constraint(shipped_out <= yb[p, f])

# ── Big-M linking constraints ────────────────────────
# If any material flows on route s->f, use_sm[s,f] must be 1.
# Total flow ≤ BIG_M * use_sm[s,f]  ensures the binary is forced to 1 when flow > 0.
for s in suppliers:
    for f in factories:
        if (s, f) in use_sm:
            total_flow = sum(xb[s, m, f] for m in materials if (s, m, f) in xb)
            model_b.add_linear_constraint(total_flow <= BIG_M * use_sm[s, f])

# Same for factory -> customer product shipments
for f in factories:
    for c in customers:
        if (f, c) in use_fc:
            total_flow = sum(zb[p, f, c] for p in products if (p, f, c) in zb)
            model_b.add_linear_constraint(total_flow <= BIG_M * use_fc[f, c])

# ── Objective ─────────────────────────────────────────
# Shipping s -> f: flat cost once per active route (use_sm), no per-unit charge
# Shipping f -> c: flat cost once per active route (use_fc), no per-unit charge

mat_cost_b = sum(val(costs, s, m) * xb[s, m, f] for (s, m, f) in xb)

ship_sm_cost_b = sum(
    val(shipping_sm, s, f) * use_sm[s, f]
    for (s, f) in use_sm
)

prod_cost_b = sum(
    val(prod_cost, p, f) * yb[p, f]
    for (p, f) in yb
    if val(prod_cost, p, f) is not None
)

ship_fc_cost_b = sum(
    val(shipping_fc, f, c) * use_fc[f, c]
    for (f, c) in use_fc
)

model_b.minimize(mat_cost_b + ship_sm_cost_b + prod_cost_b + ship_fc_cost_b)

result_b = mathopt.solve(model_b, mathopt.SolverType.GSCIP)

print(f"\nSolver status: {result_b.termination.reason}")
print(f"\nModel 2 – Total minimum cost: £{result_b.objective_value():,.2f}")

print("\n--- Material ordered per factory from each supplier ---")
total_mat_b = 0
for f in factories:
    for s in suppliers:
        for m in materials:
            if (s, m, f) in xb:
                qty = result_b.variable_values()[xb[s, m, f]]
                if qty > 1e-6:
                    ship_flat = val(shipping_sm, s, f) if (s, f) in use_sm else 0
                    c = val(costs, s, m) * qty
                    total_mat_b += c
                    print(f"  {f} ← {s} | {m}: {qty:.2f} units | material cost: £{c:.2f}")
for (s, f), bv in use_sm.items():
    bval = result_b.variable_values()[bv]
    if bval > 0.5:
        sc = val(shipping_sm, s, f)
        total_mat_b += sc
        print(f"  Fixed shipping {s}->{f}: £{sc:.2f}")
print(f"  Subtotal material + fixed inbound shipping: £{total_mat_b:.2f}")

print("\n--- Units produced per factory ---")
total_prod_b = 0
for p in products:
    for f in factories:
        if (p, f) in yb:
            qty = result_b.variable_values()[yb[p, f]]
            if qty > 1e-6:
                c = val(prod_cost, p, f) * qty
                total_prod_b += c
                print(f"  {f} | {p}: {qty:.2f} units | production cost: £{c:.2f}")
print(f"  Subtotal production: £{total_prod_b:.2f}")

print("\n--- Products shipped from factory to customer ---")
total_ship_b = 0
for p in products:
    for f in factories:
        for c in customers:
            if (p, f, c) in zb:
                qty = result_b.variable_values()[zb[p, f, c]]
                if qty > 1e-6:
                    print(f"  {f} -> {c} | {p}: {qty:.2f} units")
for (f, c), bv in use_fc.items():
    bval = result_b.variable_values()[bv]
    if bval > 0.5:
        sc = val(shipping_fc, f, c)
        total_ship_b += sc
        print(f"  Fixed shipping {f}->{c}: £{sc:.2f}")
print(f"  Subtotal fixed outbound shipping: £{total_ship_b:.2f}")


# ══════════════════════════════════════════════════════════
# MODEL 3 – Supplier rebates
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 3 – Supplier rebates (piecewise linear cost)")
print("=" * 60)

# Rebate structure: for each material, thresholds define tier boundaries.
# Rates are column names (0.1, 0.2, ...) = discount fraction.
# Thresholds are cell values = units at which that rate kicks in.


rebate_rates = [float(c) for c in rebates.columns] 

def get_tiers(material):
    """Return list of (capacity, discount_rate) for each tier for a material."""
    thresholds = [rebates.loc[material, r] for r in rebate_rates]
    # tier 0: 0 to thresholds[0], rate 0
    # tier k: thresholds[k-1] to thresholds[k], rate rebate_rates[k-1]
    # tier last: thresholds[-1] to inf, rate rebate_rates[-1]  (used stock as cap)
    tiers = [(thresholds[0], 0.0)]
    for k in range(1, len(thresholds)):
        cap_k = thresholds[k] - thresholds[k - 1]
        tiers.append((cap_k, rebate_rates[k - 1]))
    # final tier: beyond last threshold
    tiers.append((None, rebate_rates[-1]))  # None = unbounded (will be capped by stock)
    return tiers

model_c = mathopt.Model(name="supply_chain_C")

xc, yc, zc = {}, {}, {}
for s in suppliers:
    for m in materials:
        for f in factories:
            if val(stock, s, m) is not None and val(costs, s, m) is not None:
                xc[s, m, f] = model_c.add_variable(lb=0.0, ub=val(stock, s, m), name=f"x_{s}_{m}_{f}")

for p in products:
    for f in factories:
        if val(cap, p, f) is not None:
            yc[p, f] = model_c.add_variable(lb=0.0, ub=val(cap, p, f), name=f"y_{p}_{f}")

for p in products:
    for f in factories:
        for c in customers:
            if val(demand, p, c) is not None and val(cap, p, f) is not None:
                zc[p, f, c] = model_c.add_variable(lb=0.0, name=f"z_{p}_{f}_{c}")

# ── Per-supplier-material tier variables ──────────────
# For each (supplier, material) pair we split the total order into tiers.
# w[s,m,k] = units purchased in tier k from supplier s for material m
# Total order from s for m = sum_f x[s,m,f] = sum_k w[s,m,k]

w = {}  # (s, m, tier_index) -> variable
tier_info = {}  # (s, m) -> list of (capacity, discount_rate)

for s in suppliers:
    for m in materials:
        stock_val = val(stock, s, m)
        cost_val = val(costs, s, m)
        if stock_val is None or cost_val is None:
            continue
        tiers = get_tiers(m)
        tier_info[s, m] = tiers
        remaining = stock_val
        for k, (cap_k, rate_k) in enumerate(tiers):
            ub_k = min(cap_k, remaining) if cap_k is not None else remaining
            if ub_k <= 0:
                break
            w[s, m, k] = model_c.add_variable(lb=0.0, ub=ub_k, name=f"w_{s}_{m}_{k}")
            remaining -= ub_k if cap_k is not None else 0

# Link tier totals to ordered quantities
# sum_k w[s,m,k] == sum_f x[s,m,f]  (total ordered = total allocated to tiers)
for s in suppliers:
    for m in materials:
        if (s, m) not in tier_info:
            continue
        tier_total = sum(w[s, m, k] for k in range(len(tier_info[s, m])) if (s, m, k) in w)
        order_total = sum(xc[s, m, f] for f in factories if (s, m, f) in xc)
        model_c.add_linear_constraint(tier_total == order_total, name=f"tier_link_{s}_{m}")

# Same structural constraints as Model 1
for s in suppliers:
    for m in materials:
        if val(stock, s, m) is not None:
            model_c.add_linear_constraint(
                sum(xc[s, m, f] for f in factories if (s, m, f) in xc) <= val(stock, s, m)
            )

for f in factories:
    for m in materials:
        total_received = sum(xc[s, m, f] for s in suppliers if (s, m, f) in xc)
        total_used = sum(
            val(req, p, m) * yc[p, f]
            for p in products
            if val(req, p, m) is not None and (p, f) in yc
        )
        if total_used:
            model_c.add_linear_constraint(total_used <= total_received)

for p in products:
    for c in customers:
        if val(demand, p, c) is not None:
            shipped = sum(zc[p, f, c] for f in factories if (p, f, c) in zc)
            model_c.add_linear_constraint(shipped == val(demand, p, c))

for p in products:
    for f in factories:
        if (p, f) in yc:
            shipped_out = sum(zc[p, f, c] for c in customers if (p, f, c) in zc)
            model_c.add_linear_constraint(shipped_out <= yc[p, f])

# ── Objective with piecewise material cost ────────────
# Material cost for tier k = cost_per_unit * (1 - discount_rate) * w[s,m,k]
mat_cost_c = sum(
    val(costs, s, m) * (1.0 - tier_info[s, m][k][1]) * w[s, m, k]
    for (s, m, k) in w
)

ship_sm_cost_c = sum(val(shipping_sm, s, f) * xc[s, m, f] for (s, m, f) in xc)

prod_cost_c = sum(
    val(prod_cost, p, f) * yc[p, f]
    for (p, f) in yc
    if val(prod_cost, p, f) is not None
)

ship_fc_cost_c = sum(val(shipping_fc, f, c) * zc[p, f, c] for (p, f, c) in zc)

model_c.minimize(mat_cost_c + ship_sm_cost_c + prod_cost_c + ship_fc_cost_c)

result_c = mathopt.solve(model_c, mathopt.SolverType.GLOP)

print(f"\nSolver status: {result_c.termination.reason}")
print(f"\nModel 3 – Total minimum cost: £{result_c.objective_value():,.2f}")

print("\n--- Material ordered per factory from each supplier (with rebates) ---")
total_mat_c = 0
for f in factories:
    for s in suppliers:
        for m in materials:
            if (s, m, f) in xc:
                qty = result_c.variable_values()[xc[s, m, f]]
                if qty > 1e-6:
                    # Compute effective cost using tier breakdown
                    effective_cost = 0
                    if (s, m) in tier_info:
                        for k, (_, rate_k) in enumerate(tier_info[s, m]):
                            if (s, m, k) in w:
                                wqty = result_c.variable_values()[w[s, m, k]]
                                effective_cost += val(costs, s, m) * (1 - rate_k) * wqty
                    ship = val(shipping_sm, s, f) * qty
                    total_mat_c += effective_cost + ship
                    print(f"  {f} ← {s} | {m}: {qty:.2f} units | material cost: £{effective_cost:.2f} | shipping: £{ship:.2f}")
print(f"  Subtotal material + inbound shipping: £{total_mat_c:.2f}")

print("\n--- Units produced per factory ---")
total_prod_c = 0
for p in products:
    for f in factories:
        if (p, f) in yc:
            qty = result_c.variable_values()[yc[p, f]]
            if qty > 1e-6:
                c = val(prod_cost, p, f) * qty
                total_prod_c += c
                print(f"  {f} | {p}: {qty:.2f} units | production cost: £{c:.2f}")
print(f"  Subtotal production: £{total_prod_c:.2f}")

print("\n--- Products shipped from factory to customer ---")
total_ship_c = 0
for p in products:
    for f in factories:
        for c in customers:
            if (p, f, c) in zc:
                qty = result_c.variable_values()[zc[p, f, c]]
                if qty > 1e-6:
                    sc = val(shipping_fc, f, c) * qty
                    total_ship_c += sc
                    print(f"  {f} -> {c} | {p}: {qty:.2f} units | shipping cost: £{sc:.2f}")
print(f"  Subtotal outbound shipping: £{total_ship_c:.2f}")