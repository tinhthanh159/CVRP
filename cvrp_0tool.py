import numpy as np
import random
import collections
import time


# ======================
# READ VRP
# ======================
def read_vrp(file_path):
    coords, demand = {}, {}
    capacity, depot = None, None
    section = None

    with open(file_path) as f:
        for line in f:
            line = line.strip()

            if line.startswith("CAPACITY"):
                capacity = int(line.split(":")[1])

            elif line.startswith("NODE_COORD_SECTION"):
                section = "coord"
                continue
            elif line.startswith("DEMAND_SECTION"):
                section = "demand"
                continue
            elif line.startswith("DEPOT_SECTION"):
                section = "depot"
                continue
            elif line.startswith("EOF"):
                break

            if section == "coord":
                i, x, y = line.split()
                coords[int(i) - 1] = (float(x), float(y))

            elif section == "demand":
                i, d = line.split()
                demand[int(i) - 1] = int(d)

            elif section == "depot" and line != "-1":
                depot = int(line) - 1

    n = len(coords)
    return (
        np.array([coords[i] for i in range(n)]),
        [demand[i] for i in range(n)],
        capacity,
    )


# ======================
# DIST
# ======================
def create_dist(coords):
    # Khớp chuẩn TSPLIB EUC_2D: Làm tròn nguyên (Integer Rounding) để ra đúng mốc 784
    return np.round(np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)).tolist()


# ======================
# COST + PENALTY
# ======================
def route_cost(r, dist):
    c = 0.0
    for i in range(len(r) - 1):
        c += dist[r[i]][r[i + 1]]
    return c


def route_violation(r, demand, cap):
    load = sum(demand[i] for i in r)
    return max(0, load - cap)


def total_cost(routes, dist, demand, cap, k):
    cost = 0
    for r in routes:
        cost += route_cost(r, dist)
        cost += k * route_violation(r, demand, cap)
    return cost


# ======================
# GREEDY
# ======================
def greedy(coords, demand, cap, dist):
    unvisited = set(range(1, len(coords)))
    routes = []

    while unvisited:
        r = [0]
        load = 0
        cur = 0

        while True:
            cand = [i for i in unvisited if load + demand[i] <= cap]
            if not cand:
                break
            nxt = min(cand, key=lambda x: dist[cur][x])
            r.append(nxt)
            load += demand[nxt]
            unvisited.remove(nxt)
            cur = nxt

        r.append(0)
        routes.append(r)

    return routes


# ======================
# 2-OPT (INTRA-ROUTE)
# ======================
def apply_2opt(routes, dist):
    for r in routes:
        improved = True
        while improved:
            improved = False
            for i in range(1, len(r) - 2):
                for j in range(i + 1, len(r) - 1):
                    c_old = dist[r[i - 1]][r[i]] + dist[r[j]][r[j + 1]]
                    c_new = dist[r[i - 1]][r[j]] + dist[r[i]][r[j + 1]]
                    if c_new < c_old - 1e-6:
                        r[i : j + 1] = list(reversed(r[i : j + 1]))
                        improved = True
    return routes


# ======================
# DESTROY
# ======================
def random_removal(routes, ratio):
    removed = []
    new = [r[:] for r in routes]

    for r in new:
        k = max(1, int(len(r) * ratio))
        for _ in range(k):
            if len(r) > 2:
                idx = random.randint(1, len(r) - 2)
                removed.append(r.pop(idx))
    return new, removed


def worst_removal(routes, dist, ratio):
    removed, new = [], [r[:] for r in routes]

    scores = []
    for r in routes:
        for i in range(1, len(r) - 1):
            c = dist[r[i - 1]][r[i]] + dist[r[i]][r[i + 1]]
            scores.append((c, r[i]))

    scores.sort(reverse=True)

    for _, node in scores[: int(len(scores) * ratio)]:
        for r in new:
            if node in r:
                r.remove(node)
                removed.append(node)
                break

    return new, removed


# ======================
# REGRET INSERTION
# ======================
def regret_insert(routes, removed, demand, cap, dist):
    while removed:
        best_node = None
        best_regret = -1
        best_route, best_pos = None, None

        r_costs = [route_cost(r, dist) for r in routes]
        r_loads = [sum(demand[n] for n in r) for r in routes]

        for node in removed:
            options = []
            node_demand = demand[node]

            for i in range(len(routes)):
                r = routes[i]
                base_c = r_costs[i]
                for j in range(1, len(r)):
                    delta = (
                        dist[r[j - 1]][node] + dist[node][r[j]] - dist[r[j - 1]][r[j]]
                    )
                    c = base_c + delta
                    options.append((c, i, j))

            if len(options) < 2:
                if len(options) == 1:
                    best_regret = float("inf")
                    best_node = node
                    best_route = options[0][1]
                    best_pos = options[0][2]
                continue

            options.sort(key=lambda x: x[0])
            regret = options[1][0] - options[0][0]

            if regret > best_regret:
                best_regret = regret
                best_node = node
                best_route = options[0][1]
                best_pos = options[0][2]

        if best_node is not None:
            routes[best_route].insert(best_pos, best_node)
            removed.remove(best_node)
        else:
            # Fallback if somehow no best_node evaluated
            if removed:
                node = removed.pop()
                routes[0].insert(1, node)

    return routes


# ======================
# ALNS
# ======================
def alns(routes, demand, cap, dist):
    best = [r[:] for r in routes]

    for _ in range(80):
        if random.random() < 0.5:
            r, rem = random_removal(routes, 0.2)
        else:
            r, rem = worst_removal(routes, dist, 0.2)

        r = regret_insert(r, rem, demand, cap, dist)
        r = apply_2opt(r, dist)

        if total_cost(r, dist, demand, cap, 10) < total_cost(
            best, dist, demand, cap, 10
        ):
            best = [rt[:] for rt in r]

        routes = r

    return best


# ======================
# HYBRID TABU SEARCH + FREQUENCY PENALTY
# ======================
def tabu_search(routes, dist, demand, cap):
    k_penalty = 10
    F = [r[:] for r in routes]
    best = [r[:] for r in routes]

    best_cost = float("inf")
    if all(sum(demand[n] for n in r) <= cap for r in best):
        best_cost = sum(route_cost(r, dist) for r in best)

    tabu = {}
    freq_matrix = collections.defaultdict(int)
    no_improve = 0

    for it in range(200):
        best_cand_cost = float("inf")
        best_move = None
        best_cand_info = None

        r_costs = [route_cost(r, dist) for r in F]
        r_loads = [sum(demand[n] for n in r) for r in F]
        r_viols = [max(0, l - cap) for l in r_loads]

        base_cost = sum(r_costs) + k_penalty * sum(r_viols)

        for i in range(len(F)):
            if len(F[i]) <= 2:
                continue

            old_r_i = F[i]
            load_i = r_loads[i]
            viol_i = r_viols[i]

            for j in range(1, len(old_r_i) - 1):
                node = old_r_i[j]
                node_demand = demand[node]

                delta_cost_i = (
                    dist[old_r_i[j - 1]][old_r_i[j + 1]]
                    - dist[old_r_i[j - 1]][node]
                    - dist[node][old_r_i[j + 1]]
                )
                new_viol_i = max(0, load_i - node_demand - cap)
                delta_viol_i = new_viol_i - viol_i

                for k2 in range(len(F)):
                    if i == k2:
                        continue

                    old_r_k2 = F[k2]
                    viol_k2 = r_viols[k2]

                    new_viol_k2 = max(0, r_loads[k2] + node_demand - cap)
                    delta_viol_k2 = new_viol_k2 - viol_k2

                    base_delta = delta_cost_i + k_penalty * (
                        delta_viol_i + delta_viol_k2
                    )

                    for pos in range(1, len(old_r_k2)):
                        move = (node, i, k2)

                        delta_cost_k2 = (
                            dist[old_r_k2[pos - 1]][node]
                            + dist[node][old_r_k2[pos]]
                            - dist[old_r_k2[pos - 1]][old_r_k2[pos]]
                        )
                        c = base_cost + base_delta + delta_cost_k2

                        # Apply Long-term Frequency Penalty
                        c_penalized = c + freq_matrix[node] * 0.2 * k_penalty

                        if move in tabu and tabu[move] > it and c >= best_cost:
                            continue

                        if c_penalized < best_cand_cost:
                            best_cand_cost = c_penalized
                            best_move = move
                            best_cand_info = (
                                i,
                                j,
                                k2,
                                pos,
                                node,
                                c,
                            )  # store actual cost c

        if best_move is None:
            break

        cand_i, cand_j, cand_k2, cand_pos, cand_node, actual_c = best_cand_info
        best_cand = [r[:] for r in F]
        best_cand[cand_i] = F[cand_i][:cand_j] + F[cand_i][cand_j + 1 :]
        best_cand[cand_k2] = F[cand_k2][:cand_pos] + [cand_node] + F[cand_k2][cand_pos:]

        F = best_cand
        tabu[best_move] = it + random.randint(5, 12)
        freq_matrix[cand_node] += 1

        feasible = all(sum(demand[n] for n in r) <= cap for r in F)

        if feasible and actual_c < best_cost - 1e-6:
            best = [r[:] for r in F]
            best_cost = actual_c
            no_improve = 0
        else:
            no_improve += 1
            if no_improve > 120:
                break

        # adaptive k
        viol = sum(max(0, sum(demand[n] for n in r) - cap) for r in F)
        k_penalty = k_penalty * 1.05 if viol > 0 else k_penalty * 0.95
        k_penalty = max(1, min(k_penalty, 5000))

    return best


# ======================
# MAIN
# ======================
if __name__ == "__main__":
    coords, demand, capacity = read_vrp("A-n32-k5.vrp")
    dist = create_dist(coords)

    best_global = None
    best_global_cost = float("inf")
    no_improve_global = 0

    start_cpu_time = time.process_time()

    for start in range(100):  # multi-start
        r = greedy(coords, demand, capacity, dist)
        r = apply_2opt(r, dist)
        r = alns(r, demand, capacity, dist)
        r = tabu_search(r, dist, demand, capacity)
        r = apply_2opt(r, dist)

        c = sum(route_cost(rt, dist) for rt in r)
        if c < best_global_cost - 1e-6:
            best_global = [rt[:] for rt in r]
            best_global_cost = c
            no_improve_global = 0
        else:
            no_improve_global += 1
            if no_improve_global > 150:
                break

    print("🔥 BEST COST:", best_global_cost)

    for i, r in enumerate(best_global):
        print(f"Vehicle {i}: {r}")

    end_cpu_time = time.process_time()
    print(f"\n⏱️ CPU time (s): {end_cpu_time - start_cpu_time:.2f}")
