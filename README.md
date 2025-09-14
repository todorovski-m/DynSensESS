# DynSensESS

A framework for dynamic simulation and sensitivity-based ranking of buses for **Simple Energy Storage Systems (SESS)** placement in power systems.
The workflow combines **fault analysis**, **trajectory sensitivity**, and **time-domain simulation** to evaluate the effectiveness of SESS for improving frequency stability.

## Workflow

1. **Find the worst fault**

   Simulate all possible bus faults and identify the most critical one based on the stability metric F = ∫(ω - 1)^2 dt, where ω is the center of inertia frequency deviation in per unit (p.u.).

2. **Calculate bus rankings**
   - **Full simulation ranking**: run nonlinear time-domain simulations with SESS on each bus.
   - **Linear sensitivity ranking**: compute trajectory sensitivities (fast approximation).

3. **Simulate with SESS at best-ranked buses**
   Place SESS units on the top-ranked buses and compare performance against the base case.


## Dependencies

This project depends on a custom fork of [ANDES](https://github.com/todorovski-m/andes/tree/simple-ess) with added support for **Simple Energy Storage Systems (SESS)** models. You must use the `simple-ess` branch.

To install:

```bash
git clone https://github.com/todorovski-m/andes.git
cd andes
git checkout simple-ess
pip install -e .
```
More details on installing ANDES in development mode can be found in the [official documentation](https://docs.andes.app/en/latest/getting_started/install.html#develop-install).

## Case Data
The data for the IEEE 39-bus system is included in the `case39.xlsx` using ANDES data format. The same system with reduced inertia is in `case39s.xlsx`.

## Usage

All settings are in `config.toml`.

1. **Find the worst fault**

Run fault simulations for all buses and store results:
```bash
python all_faults.py --section case39 --config config.toml
```
This produces a compressed JSON file with trajectories and fault severities `all_faults-case39.json.gz` and the worst fault info `worst_fault-case39.txt`.

2. **Calculate bus rankings**
- **Full simulation ranking**:
```bash
python sensitivity_simulation.py --config config.toml --section case39
```
This generates a compressed JSON file `all_sensitivities-case39.json.gz` containing: base-case and perturbed frequency trajectories, sensitivity estimates and F metrics for each bus, and a CSV file `case39-bus_rank.txt` with buses and their F values.

- **Linear sensitivity ranking**:
```bash
python sensitivity_linear.py --config config.toml --section case39
```
This generates a CSV file `case39-bus_rank-linear.txt` containing buses and their F values.

3. **Simulate SESS on best-ranked buses**

Run nonlinear simulations with SESS at the top-n ranked buses using linear sensitivity ranking:
```bash
python simulation_best_buses.py --config config.toml --section case39 --rank linear
```
or using simulation based ranking:
```
python simulation_best_buses.py --config config.toml --section case39 --rank simulation
```
The script produces:
 - Frequency trajectories with and without SESS
 - Power injection profiles of SESS
 - CSV files with time series `case39-rank_linear.csv` (with --rank linear) or `case39-rank_nonlin.csv` (with --rank simulation) where the frequency data is stored. SESS power data is in `case39-ESS-rank_lin.csv` and it is produced only when --rank linear is used.

## Example Results for case39
Frequency deviation over time with and without SESS

![Frequency deviation](images/case39-plot.png)

Power injection profile of SESS

![Power injection](images/case39-ESS.png)
