# Supply Chain Optimisation

Manav Sharma

This project builds linear and mixed-integer programming models of a three-tier supply chain (suppliers → factories → customers) with Google OR-Tools MathOpt. Each model decides which raw materials to buy from which supplier, where to make each product, and how to deliver to customers, at the lowest total cost. The three models are:

1. **Per-unit shipping:** a linear program.
2. **Fixed shipping charge per route:** a mixed-integer program.
3. **Supplier volume rebates:** per-unit shipping plus tiered discounts on large orders.

## Repository contents

| File | Description |
| --- | --- |
| `supply_chain_optimisation.py` | All three models and their cost reports. |
| `supply_chain_data.xlsx` | Input data in nine sheets (listed below). |
| `requirements.txt` | The Python packages needed to run the code. |

## Running it

```bash
pip install -r requirements.txt
python supply_chain_optimisation.py   # reads supply_chain_data.xlsx from the current folder
```

The script prints each model's total cost, followed by what is ordered, produced and shipped, and the cost of each.

## The network

There are **5 suppliers**, **4 raw materials**, **3 factories**, **4 products** and **4 customers**. The data sheets are:

| Sheet | Contents |
| --- | --- |
| Supplier stock | Units of each material each supplier has. |
| Raw material costs | Each supplier's price per unit of each material. |
| Supplier rebates | Order sizes at which 10%, 20%, 30%, 40% and 50% discounts start, for each material. |
| Raw material shipping | Cost to ship from each supplier to each factory. |
| Product requirements | Materials needed to make one unit of each product. |
| Production capacity | Maximum units of each product each factory can make. |
| Production cost | Cost to make one unit of each product at each factory. |
| Customer demand | Units of each product each customer orders. |
| Shipping costs | Cost to ship from each factory to each customer. |

Factories can buy from several suppliers, and customers can be supplied by several factories.

## Model 1: per-unit shipping (linear program)

### Decision variables

| Variable | Meaning | Upper bound |
| --- | --- | --- |
| `x[s,m,f]` | Units of material `m` bought from supplier `s` for factory `f`. | Supplier stock |
| `y[p,f]` | Units of product `p` made at factory `f`. | Production capacity |
| `z[p,f,c]` | Units of product `p` shipped from factory `f` to customer `c`. | None |

### Constraints

| # | Constraint | Purpose |
| --- | --- | --- |
| C1 | `Σf x[s,m,f] ≤ stock[s,m]` | A supplier can't sell more than it has. |
| C2 | `Σp req[p,m]·y[p,f] ≤ Σs x[s,m,f]` | A factory can't use more of a material than it received. |
| C3 | `Σf z[p,f,c] = demand[p,c]` | Every customer gets exactly what it ordered. |
| C4 | `Σc z[p,f,c] ≤ y[p,f]` | A factory can't ship more than it made. |

### Objective

Minimise material cost, inbound shipping, production cost and outbound shipping. Both shipping costs are charged per unit, so the problem stays a pure linear program, solved with GLOP.

### Result

| Cost component | Amount |
| --- | --- |
| Raw materials | £24,610.00 |
| Inbound shipping (per unit) | £21,840.00 |
| Production | £1,865.00 |
| Outbound shipping (per unit) | £1,000.00 |
| **Total minimum cost** | **£49,315.00** |

Inbound shipping is almost as large as the material cost itself, because every unit of material pays the full route charge.

## Model 2: fixed shipping charge per route (mixed-integer program)

Here a route's shipping charge is paid **once** if anything travels on it, no matter how much.

### Additional variables

- `use_sm[s,f]`: binary, 1 if any material goes from supplier `s` to factory `f`.
- `use_fc[f,c]`: binary, 1 if any product goes from factory `f` to customer `c`.

### Additional constraints (big-M linking, M = 10,000)

```
Σm x[s,m,f] ≤ M · use_sm[s,f]     # any flow on a supplier route switches its charge on
Σp z[p,f,c] ≤ M · use_fc[f,c]     # any flow on a customer route switches its charge on
```

M is far larger than any possible flow, so these constraints never limit quantities. They only force the binary to 1 when a route is used. In the objective, the per-unit shipping terms become `ship_cost × use[route]`. The model is solved with SCIP.

### Result

| Cost component | Amount |
| --- | --- |
| Raw materials | £29,340.00 |
| Inbound shipping (flat fee on 9 routes) | £520.00 |
| Production | £1,915.00 |
| Outbound shipping (flat fee on 7 routes) | £335.00 |
| **Total minimum cost** | **£32,110.00** (35% below Model 1) |

With flat shipping charges, it pays to send large orders down a few routes and to buy from suppliers that were too expensive to ship from per unit. Material spending actually **rises** by £4,730, but inbound shipping falls from £21,840 to £520. Production also shifts: Factory C now makes 7 units of Product A instead of 2, because cheap flat-rate supply makes it the better place to produce them.

## Model 3: supplier volume rebates

Model 3 keeps Model 1's per-unit shipping and adds volume rebates. Once an order from one supplier passes a threshold, the units above it are discounted at that tier's rate:

| Material | 10% off from | 20% off from | 30% off from | 40% off from | 50% off from |
| --- | --- | --- | --- | --- | --- |
| A | 5 units | 8 units | 13 units | 15 units | 20 units |
| B | 5 units | 10 units | 15 units | 20 units | 25 units |
| C | 15 units | 20 units | 25 units | 30 units | 35 units |
| D | 10 units | 15 units | 20 units | 30 units | 45 units |

### How it's modelled

Each supplier's total order of a material is split into **tier variables** `w[s,m,k]`, one per discount tier. Each tier's upper bound is its width. A linking constraint makes the tiers add up to the total ordered: `Σk w[s,m,k] = Σf x[s,m,f]`. Each tier is priced at `cost × (1 − rate_k)`. The model is solved with GLOP.

### Result and a known limitation

The solver reports a total of **£40,853.50**. This is a **lower bound**, not the true minimum cost.

Because the discount grows with volume, the cost curve is concave: each extra unit is cheaper than the last. In a linear program with tier variables, nothing forces the full-price tier to be filled before the discounted ones. The solver therefore puts units into the cheaper, deeper-discount tiers first. For example, Supplier D's 17 units of Material C are costed at £3,135 (5 discounted units plus 12 at full price), but the correct cost is £3,192 (15 at full price plus 2 discounted).

A correct model needs a binary variable per tier, plus constraints that only allow a tier to be used once the previous tier is full.

The per-factory material costs printed for Model 3 are also overstated. Each factory's row includes the supplier's entire order of that material, so orders split across factories are counted more than once. The total cost the solver reports isn't affected.

## Summary

| Model | Type | Solver | Total cost |
| --- | --- | --- | --- |
| 1. Per-unit shipping | Linear program | GLOP | £49,315.00 |
| 2. Fixed route shipping | Mixed-integer program | SCIP | £32,110.00 |
| 3. Volume rebates | Linear program | GLOP | £40,853.50 (lower bound, see above) |

How shipping is charged shapes the whole network. Per-unit charges push the model to buy from nearby suppliers, while flat charges reward consolidating orders onto fewer routes, even at a higher material price.
