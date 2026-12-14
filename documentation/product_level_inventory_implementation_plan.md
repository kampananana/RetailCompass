# Product-Level Sales Forecasting and Inventory Planning

**Status:** Proposed implementation plan; data and policy decisions are required
before operational recommendations are enabled.  
**Date:** 2026-12-03  
**Scope:** `retail_forecast_horizon_lab`

## 1. Purpose

Extend the lab from forecasting total sales to producing demand forecasts and
stock recommendations for each product. The system should not treat inventory
as another sales-forecasting target. Instead, it should forecast demand per
product and combine that forecast with stock on hand, incoming supply, supplier
lead time, and an agreed replenishment policy.

The inventory calculation is deterministic business logic around the demand
forecast. A separate machine-learning model for stock levels is not required
for the first implementation.

This is a working plan based on the current repository and the requested scope.
It is not a finalized business specification: the open decisions in Section 10
must be resolved before operational recommendations are enabled.

## 2. Current data and feasibility

The bundled `data/retail-daily-sales.csv` contains 1,000 rows from
2023-01-05 through 2024-12-31. It has `date`, `store_id`, `store_region`,
`product_category`, `product_name`, `units_sold`, `unit_price`,
`total_revenue`, and `discount_pct`.

| Observed fact | Implementation impact |
|---|---|
| 40 non-empty product names and 8 categories | Product-name forecasts can be explored, but a product name is not guaranteed to be a stable SKU identifier. |
| One row has no `product_name` | Missing product keys must be reported and excluded from product-level forecasts, not silently assigned to an item. |
| 20 stores and 577 observed store/product-name combinations | Store-level recommendations are possible in principle, but each store/item series is especially sparse. |
| Only 18–34 rows per product name across all stores in this two-year file | Independent per-item models will often have too little history. Start with simple/intermittent-demand baselines and category-level fallback; treat results as exploratory. |
| No stable `sku_id`, on-hand stock, reservations, purchase orders, receipts, supplier lead times, or service-level policy | Product demand can be prototyped from `product_name`; reliable stock positions and order quantities cannot yet be calculated. |
| Sales are recorded as dated rows, not a confirmed complete product-by-day availability ledger | Do not assume a missing product/date row always means zero demand. Stockouts and incomplete recording can make sales lower than true demand. |

The current file is enough to prototype product-name demand aggregation and
profile sparsity. It is not enough to validate SKU-level stocking decisions.
Before inventory recommendations are used, obtain stable product identifiers
and inventory/supply history at the same stocking location.

## 3. Working requirements

These requirement IDs are derived from the current request and should be
confirmed with the business owner before implementation.

| ID | Requirement |
|---|---|
| REQ-001 | Ingest dated product sales keyed by a stable SKU identifier; support a stocking location such as `store_id` when the decision is location-specific. |
| REQ-002 | Build separate demand series per SKU (and location, when selected) without mixing products or treating unknown availability as zero demand. |
| REQ-003 | Forecast product demand with methods appropriate to the available history, including an explicit fallback for sparse/intermittent items. |
| REQ-004 | Evaluate notebook forecasts using a single chronological holdout per SKU/group; do not use rolling test origins or reveal test actuals while forecasting. |
| REQ-005 | Calculate inventory position, lead-time demand, safety stock, reorder point, and suggested order quantity only when the required stock, supply, and policy inputs are present. |
| REQ-006 | Show product-level forecasts and explainable stock recommendations, including missing-input, insufficient-history, and model-failure statuses. |
| REQ-007 | Preserve the existing aggregate-sales workflow while adding and testing a separate product/inventory workflow. |

## 4. Data contract to agree and obtain

Use stable IDs for joins. Names and categories are display attributes, not
reliable keys. `store_id` is required when stock is held and replenished per
store; omit it from the forecast key only when inventory is genuinely pooled
across locations.

### Sales history

Required fields:

- `date` — date of sale or demand observation.
- `sku_id` — stable product/SKU key.
- `units_sold` — units sold in that observation.
- `store_id` or `location_id` — required for store/location-level stocking.

Useful optional fields include product name/category, price, promotion,
returns/cancellations, and a reliable in-stock/availability indicator. If sales
are recorded only when an item is available, stockout periods must be flagged:
observed sales during a stockout are censored demand, not proof of zero demand.

### Product and inventory inputs

Obtain or define:

- Product master: `sku_id`, display name, category, active/launch/discontinue
  dates, pack size, and minimum order quantity where applicable.
- Inventory snapshots: snapshot date, SKU, location, on-hand quantity,
  reservations/allocations, backorders, and confirmed on-order quantity.
- Purchase-order/receipt history: order date, SKU, location/supplier, ordered
  quantity, expected receipt date, actual receipt date, and received quantity.
- Supplier policy: expected or observed lead time, review cadence, supplier,
  pack-size constraints, and any minimum/maximum stock limits.
- Business policy: target service level or an explicitly chosen days-of-supply
  rule, plus relevant stockout/holding costs if cost-based optimization is
  desired.

Do not silently substitute default values for missing inventory or lead-time
inputs. Mark the recommendation unavailable and explain what is missing.

## 5. Proposed design

### 5.1 Product demand preparation

1. Validate required columns and stable keys; report rows with missing dates,
   SKU IDs, location IDs, or invalid/negative quantities.
2. Aggregate sales by date and `(sku_id, location_id)` (or by SKU alone for
   pooled stock).
3. Keep data-quality status separate from the numeric series. Fill a missing
   date with zero only when the source confirms the item was observed and
   available for sale that period; otherwise keep it unknown or exclude it from
   training/evaluation.
4. Record each series' history length, non-zero periods, zero share, date range,
   and availability/stockout coverage. Use these facts to gate model choice and
   display confidence limitations.

The current `prepare_series` function handles one aggregate series at a time.
Add product-key grouping as a separate helper/module rather than changing the
existing aggregate notebook and Flask workflows unexpectedly.

### 5.2 Demand forecasting

Start with a per-series candidate set and transparent fallback rules:

- Naive and seasonal-naive baselines for comparison.
- Croston SBA for sparse/intermittent demand, when zero periods are known.
- ARIMA/SARIMA, Prophet, or lag-feature Random Forest only when the series has
  enough valid history for the selected frequency and model.
- Category-level or pooled/global fallback when an individual SKU has too few
  observations; do not claim a precise independent model for every sparse SKU.

The current data suggests starting with product-level weekly profiling and
intermittent-demand baselines. Daily demand can be added when availability data
supports trustworthy daily zeros. The frequency and horizon should ultimately
match replenishment lead times and the review cadence.

Do not select a model by training-set fit. Use one fixed chronological
train/holdout boundary, forecast the entire holdout from its training values,
and score afterward. Keep the existing notebook rule: no rolling test origins.
Use per-item metrics as well as portfolio/category aggregates so high-volume
products do not hide poor performance on low-volume products. Avoid interpreting
MAPE for zero-actual periods; report MAE, WAPE, bias, and non-zero-point counts.

### 5.3 Inventory planning

For each SKU/location and recommendation timestamp, calculate:

```text
inventory_position = on_hand + confirmed_on_order - reserved - backordered
lead_time_demand = forecast demand over the supplier lead-time window
reorder_point = lead_time_demand + safety_stock
order_up_to = forecast demand over lead time plus review period + safety_stock
suggested_order = max(order_up_to - inventory_position, 0)
```

Apply pack size/minimum-order rules only after the raw suggested quantity is
calculated. Safety stock must be based on an agreed service-level or
days-of-supply policy and calibrated forecast uncertainty. Do not present an
arbitrary buffer as statistically validated safety stock. If historical
receipts, lead times, or inventory snapshots are absent, show forecast demand
but mark the order recommendation as not calculable.

### 5.4 User-visible output

Add a distinct product/inventory workflow to the local Flask app; do not replace
the current aggregate-sales page. The product result should provide:

- SKU/name and location, forecast date/horizon, forecast units, selected method,
  and data-quality/model status.
- On-hand, on-order, reserved/backordered units, inventory position,
  lead-time demand, safety stock, reorder point, and suggested order quantity
  when the inputs support them.
- An explanation for each unavailable or low-confidence recommendation.
- Downloadable CSV output for forecasts and stock recommendations.

## 6. Implementation phases and executable tasks

### Phase 1 — Data readiness and scope confirmation

**Plan items:** 1.1 define stock grain; 1.2 confirm input contracts.

- [ ] T001 [Plan:1.1] Confirm whether recommendations are per SKU across all stores or per SKU and `store_id`; record the chosen grain in this document.
- [ ] T002 [Plan:1.2] Obtain representative sales, inventory snapshot, purchase-order/receipt, product-master, and supplier-lead-time files; document their owners and refresh cadence.
- [ ] T003 [Plan:1.2] Agree on the demand frequency, forecast horizon, service-level or days-of-supply policy, pack-size/MOQ handling, and minimum history thresholds.

### Phase 2 — Product-series preparation

**Plan items:** 2.1 validate/normalize product keys; 2.2 create per-item time series.

- [ ] T004 [Plan:2.1] Add product-input validation and a clear missing/invalid-key report in `retail_forecast_horizon_lab/forecasting.py` or a dedicated product-data module; do not modify the existing aggregate route's input contract.
- [ ] T005 [Plan:2.2] Implement product/location aggregation and availability-aware period completion in a dedicated product forecasting module; add tests proving SKU/location series never mix and unknown periods are not zero-filled.
- [ ] T006 [Plan:2.2] Add a product-history profile with period count, non-zero count, zero share, date coverage, and stockout/availability coverage.

### Phase 3 — SKU demand forecasts and fixed-holdout evaluation

**Plan items:** 3.1 demand-profile routing; 3.2 product forecasts; 3.3 fixed-holdout validation.

- [ ] T007 [Plan:3.1] Add explicit sparse/regular-history checks and baseline/fallback routing; use Croston SBA only when zero-demand observations are trustworthy.
- [ ] T008 [Plan:3.2] Reuse compatible existing model runners to forecast each eligible SKU/location series, keeping any category/global fallback and model status visible.
- [ ] T009 [Plan:3.3] Add a single chronological holdout evaluator for product forecasts; assert training dates precede test dates and no test actual enters feature generation or model fitting.
- [ ] T010 [Plan:3.3] Report per-SKU MAE, WAPE, bias, non-zero actual counts, and category/portfolio aggregates; explicitly mark insufficient-history series.

### Phase 4 — Inventory calculations

**Plan items:** 4.1 inventory position; 4.2 reorder outputs.

- [ ] T011 [Plan:4.1] Create a dedicated inventory-planning module to join forecasts with timestamped stock, reservations/backorders, and confirmed incoming orders.
- [ ] T012 [Plan:4.2] Implement lead-time demand, safety-stock policy, reorder point, order-up-to level, and pack-size/MOQ rounding with input validation and unit tests.
- [ ] T013 [Plan:4.2] Return an explicit unavailable status when inventory position, lead time, or agreed policy inputs are missing; never emit a success-shaped zero order.

### Phase 5 — App integration, validation, and documentation

**Plan items:** 5.1 product workflow; 5.2 end-to-end checks; 5.3 user guidance.

- [ ] T014 [Plan:5.1] Add a separate product/inventory page and upload/result flow in `retail_forecast_horizon_lab/app.py` and `retail_forecast_horizon_lab/templates/`; preserve the existing aggregate `/run` behavior.
- [ ] T015 [Plan:5.1] Add downloadable product forecast and inventory recommendation CSVs with clear SKU/location/date keys and status columns.
- [ ] T016 [Plan:5.2] Test missing/invalid product keys, sparse history, stockout/unknown availability, missing inventory data, multiple locations, forecast failures, and deterministic fixed-holdout boundaries.
- [ ] T017 [Plan:5.2] Validate recommendations against a manually calculated sample SKU/location and, once historical inventory exists, compare simulated stockout/fill-rate outcomes with a simple baseline policy.
- [ ] T018 [Plan:5.3] Update `retail_forecast_horizon_lab/README.md` and the relevant explanation guides with required inputs, formulas, limitations, and the fixed-holdout evaluation protocol.

## 7. Testing strategy and acceptance criteria

### Test layers

1. **Data unit tests:** required columns, missing SKU/location, duplicate records,
   date parsing, availability-aware zero handling, and independent series per key.
2. **Forecast unit tests:** model routing by history, forecast length/date index,
   no cross-SKU leakage, fixed chronological holdout, and visible failure/status
   behavior.
3. **Inventory unit tests:** inventory-position arithmetic, lead-time/review
   windows, safety-stock policy, non-negative quantity, MOQ/pack rounding, and
   missing-input handling.
4. **App integration tests:** upload representative files, render SKU/location
   results, and download CSVs while confirming the existing aggregate route is
   unchanged.
5. **Historical policy validation:** only after inventory and receipt histories
   are provided, simulate the policy against observed supply/demand and compare
   service level, stockouts, and average/excess inventory with a simple baseline.

### Definition of done

- Each forecast and stock recommendation is keyed to the intended SKU and
  location, with no records crossing product boundaries.
- Missing product keys, unknown availability, inadequate history, and missing
  stock/supply inputs are reported explicitly.
- Notebook validation uses one fixed chronological holdout, not rolling test
  origins; test actuals are used only after predictions.
- Forecast accuracy is reported separately from inventory-policy outcomes.
- Order quantity is not presented as operationally reliable until the required
  inventory/supply fields and policy settings are confirmed and validated.
- Existing aggregate-sales tests and workflows continue to pass.

## 8. Suggested project structure

```text
retail_forecast_horizon_lab/
  product_forecasting.py       # product-key validation, series and forecasts
  inventory_planning.py        # stock position and replenishment arithmetic
  templates/
    inventory.html             # separate product/inventory workflow
  tests/
    test_product_forecasting.py
    test_inventory_planning.py
    test_inventory_routes.py
```

The final module names can follow existing project conventions. Keep product
forecasting and inventory arithmetic separate from the current single-series
helpers where that avoids changing established aggregate behavior.

## 9. Constraints and risks

- **Sparse SKU history:** the current 18–34 rows per product-name are not enough
  to justify complex independent models. Start with transparent baselines,
  category/global fallback, and low-confidence labels.
- **Unobserved stockouts:** sales are not always equal to unconstrained demand.
  Without availability or stockout history, forecasts can learn under-demand.
- **Missing stable SKU key:** product names can change, collide, or refer to
  variants. Obtain or establish stable IDs before inventory joins.
- **Inventory state is time-sensitive:** stock recommendations must use a
  timestamped snapshot and known incoming supply; stale on-hand values can make
  the order quantity wrong.
- **Policy decisions are business-specific:** lead time, review cadence, service
  level, costs, MOQ, and pack size must be supplied or explicitly approved.
- **Fixed-holdout uncertainty:** one chronological test block complies with the
  current notebook requirement but provides limited evidence on a short/sparse
  history. Show that limitation rather than introducing rolling-origin tests.

## 10. Decisions required before implementation

1. Is the stock decision per product across the whole business, or per product
   and store/location?
2. Can the data owner supply a stable SKU ID and product-level sales history
   with trustworthy availability/stockout information?
3. Can they supply timestamped on-hand/on-order/reservation data and historical
   purchase orders/receipts with supplier lead times?
4. What demand frequency, replenishment review cadence, and forecast horizon
   should recommendations cover?
5. What service level or days-of-supply policy should define safety stock?
6. Should first delivery remain an exploratory recommendation/export, or may it
   eventually trigger purchase orders? The initial implementation should not
   place orders automatically.

## 11. Requirement mapping

| Requirement | Plan items | Evidence on completion |
|---|---|---|
| REQ-001 | 1.1, 1.2, 2.1 | Validated SKU/location data contract and product-input validation |
| REQ-002 | 2.1, 2.2 | Availability-aware product series and isolation tests |
| REQ-003 | 3.1, 3.2 | Per-item forecast outputs, model status, and sparse-history fallback |
| REQ-004 | 3.3 | Fixed-holdout evaluator and tests showing no rolling origins or leakage |
| REQ-005 | 4.1, 4.2 | Inventory-planning calculations and policy unit tests |
| REQ-006 | 5.1, 5.2 | Product result page, explanations, status handling, and CSV downloads |
| REQ-007 | 2.1, 5.1, 5.2, 5.3 | Existing aggregate workflow tests pass; docs cover both paths |
