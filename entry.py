"""Build a looped express network, bend it towards demand, then add local spurs."""
import json
import math
import sys
from itertools import combinations

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, floyd_warshall, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def bridge_length(neighbors, distance):
    """Sum critical links with a depth-first low-link traversal."""
    order = [-1] * len(neighbors)
    clock = 0
    total = 0.0

    def visit(i, parent):
        nonlocal clock, total
        clock += 1
        low = order[i] = clock
        for j in neighbors[i]:
            if j == parent:
                continue
            if order[j] < 0:
                back = visit(j, i)
                if back > order[i]:
                    total += distance[i, j]
                low = min(low, back)
            else:
                low = min(low, order[j])
        return low

    visit(0, -1)
    return total if clock == len(neighbors) else float('inf')


def refine(routes, distance, candidates, exposure, target, demand=None):
    """Rewire corridors while keeping both short trips and redundancy."""
    rng = np.random.default_rng(8931)
    n = len(distance)
    current = nx.to_numpy_array(routes, nodelist=range(n)) * distance
    direct = np.maximum(distance, 1e-6)
    multiplier = 1 / direct
    core = min(n, 25)
    neighbors = [set(routes[i]) for i in range(n)]
    pool = sorted(set(candidates) | {tuple(sorted(e)) for e in routes.edges})
    costs = np.array([distance[i, j] for i, j in pool])
    active = np.array([routes.has_edge(*e) for e in pool])

    # An alternate search credits corridors that spare us a future spur.
    # Charge once per cell, even where several lines overlap.
    credit = 0.0
    if demand is not None:
        points, weight, peaks = demand
        local = cKDTree(points)
        reach = []
        covered = np.zeros(len(points), dtype=int)
        price = max(np.quantile(weight, 0.85), 1.0)
        saving = np.minimum(weight / price, 1.5) * 0.22
        for k, (i, j) in enumerate(pool):
            a, b = peaks[i], peaks[j]
            ids = np.array(local.query_ball_point((a + b) / 2, costs[k] / 2 + 1), dtype=int)
            ids = ids[line_distances(points[ids], a, b) < 0.999]
            reach.append(ids)
            if active[k]:
                covered[ids] += 1
        credit = saving[covered > 0].sum()

    def objective():
        critical = bridge_length(neighbors, distance)
        if not math.isfinite(critical):
            return critical
        length = current.sum() / 2
        stretch = floyd_warshall(current, directed=False) * multiplier
        all_trips = stretch.sum() / (n * (n - 1))
        inner = stretch[:core, :core].sum() / (core * (core - 1))
        return (length - credit + 4.5 * max(0, critical - length * exposure)
                + 1700 * max(0, all_trips - target)
                + 950 * max(0, inner - target - 0.01))

    def flip(k):
        nonlocal credit
        i, j = pool[k]
        if active[k]:
            neighbors[i].remove(j)
            neighbors[j].remove(i)
            current[i, j] = current[j, i] = 0
        else:
            neighbors[i].add(j)
            neighbors[j].add(i)
            current[i, j] = current[j, i] = costs[k]
        if demand is not None:
            ids = reach[k]
            if active[k]:
                covered[ids] -= 1
                credit -= saving[ids[covered[ids] == 0]].sum()
            else:
                credit += saving[ids[covered[ids] == 0]].sum()
                covered[ids] += 1
        active[k] = not active[k]

    value = best = objective()
    saved = active.copy()
    # Fixed step count gives the same result regardless of host speed.
    for step in range(24000):
        if step == 14000:
            for k in np.flatnonzero(saved != active):
                flip(k)
            value = best
        temperature = (2.3 * 0.045 ** (step / 14000) if step < 14000
                       else 1.15 * 0.025 ** ((step - 14000) / 10000))
        changed = [int(rng.integers(len(pool)))]
        if rng.random() < 0.78:
            other = np.flatnonzero(active != active[changed[0]])
            if len(other):
                changed.append(other[rng.integers(len(other))])
        for k in changed:
            flip(k)
        trial = objective()
        if trial <= value or rng.random() < math.exp((value - trial) / temperature):
            value = trial
            if value < best:
                saved, best = active.copy(), value
        else:
            for k in changed:
                flip(k)
    return [edge for edge, used in zip(pool, saved) if used]


def backbone(peaks, exposure, points, weight):
    """Use short links to remove bridges and reduce long trips between clusters."""
    n = len(peaks)
    distance = cdist(peaks, peaks)
    tree = minimum_spanning_tree(distance).tocoo()
    routes = nx.Graph()
    routes.add_nodes_from(range(n))
    routes.add_edges_from(zip(tree.row.tolist(), tree.col.tolist()))
    if n <= 2:
        return [list(routes.edges)]
    first = min(25, n)
    pairs = np.triu_indices(n, 1)
    core = np.triu_indices(first, 1)
    direct = np.maximum(distance, 1e-6)
    target = 1.336

    def quality(graph):
        adj = nx.to_numpy_array(graph, nodelist=range(n)) * distance
        paths = floyd_warshall(adj, directed=False)
        stretch = paths / direct
        length = adj.sum() / 2
        if not np.isfinite(paths).all():
            return float('inf')
        # An edge is critical only if it has no alternate route.
        bridges = sum(distance[i, j] for i, j in nx.bridges(graph))
        excess = max(0, bridges - length * exposure)
        return (length + 3.6 * excess
                + length * (5 * max(0, stretch[pairs].mean() - target)
                            + 2 * max(0, stretch[core].mean() - target - 0.02)))

    # Build a short-edge spanner. Later sweeps exchange expensive links.
    nearest = sorted((distance[i, j], int(i), int(j)) for i, j in zip(*pairs))
    adj = nx.to_numpy_array(routes, nodelist=range(n)) * distance
    paths = floyd_warshall(adj, directed=False)
    for length, i, j in nearest:
        if paths[i, j] <= 1.91 * length:
            continue
        routes.add_edge(i, j)
        via = paths[:, i, None] + length + paths[None, j, :]
        paths = np.minimum(paths, np.minimum(via, via.T))

    def delete_excess():
        best = quality(routes)
        for i, j in sorted(routes.edges, key=lambda e: -distance[e]):
            routes.remove_edge(i, j)
            value = quality(routes)
            if value < best:
                best = value
            else:
                routes.add_edge(i, j)

    local = np.argsort(distance, axis=1)[:, 1:6]
    candidates = [(i, j) for d, i, j in nearest
                  if d <= nearest[min(len(nearest) - 1, n * 3)][0]
                  or j in local[i] or i in local[j]]
    for _ in range(n):
        current = quality(routes)
        best, choice = current, None
        for i, j in candidates:
            if routes.has_edge(i, j):
                continue
            routes.add_edge(i, j)
            value = quality(routes)
            if value < best:
                best, choice = value, (i, j)
            routes.remove_edge(i, j)
        if choice is None:
            break
        routes.add_edge(*choice)
    delete_excess()
    for _ in range(2):
        best = quality(routes)
        for a, b in sorted(routes.edges, key=lambda e: -distance[e]):
            routes.remove_edge(a, b)
            choice = (a, b)
            for i, j in candidates:
                if distance[i, j] >= distance[a, b] or routes.has_edge(i, j):
                    continue
                if (routes.degree(a) == 0 and a not in (i, j)
                        or routes.degree(b) == 0 and b not in (i, j)):
                    continue
                routes.add_edge(i, j)
                value = quality(routes)
                if value < best:
                    best, choice = value, (i, j)
                routes.remove_edge(i, j)
            routes.add_edge(*choice)
        delete_excess()
    original = sorted((min(i, j), max(i, j)) for i, j in routes.edges)
    alternative = refine(routes, distance, candidates, exposure, target)
    variants = [original]
    for edges in (alternative, refine(routes, distance, candidates, exposure, target,
                                      (points, weight, peaks))):
        if edges not in variants:
            variants.append(edges)
    return variants


def line_distances(points, a, b):
    delta = b - a
    part = ((points - a) @ delta) / max(1e-12, delta @ delta)
    diff = points - a - part.clip(0, 1)[:, None] * delta
    return np.einsum('ij,ij->i', diff, diff)


def shape_corridors(points, weight, peaks, edges):
    """Choose a shallow bend for each trunk, rewarding only new residents."""
    spatial = cKDTree(points)
    options = []
    counts = np.zeros(len(points), dtype=int)
    for i, j in edges:
        a, b = peaks[i], peaks[j]
        length = math.dist(a, b)
        ids = np.array(spatial.query_ball_point((a + b) / 2, length / 2 + 2.5), dtype=int)
        group = points[ids]
        straight = ids[line_distances(group, a, b) <= 0.999]
        counts[straight] += 1
        variants = [(0, None, straight)]
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / max(length, 1e-9)
        for f in (0.25, 0.5, 0.75):
            for shift in np.arange(-1.35, 1.36, 0.09):
                mid = (a + (b - a) * f + normal * shift).clip(-30.4, 30.4)
                extra = math.dist(a, mid) + math.dist(mid, b) - length
                if extra < 1e-6 or extra > 0.041 * length:
                    continue
                near = np.minimum(line_distances(group, a, mid), line_distances(group, mid, b))
                variants.append((extra, mid, ids[near <= 0.999]))
        options.append(variants)

    selection = [0] * len(edges)
    rent = np.quantile(weight, 0.85) * 2.5
    for _ in range(3):
        for k, variants in enumerate(options):
            counts[variants[selection[k]][2]] -= 1
            available = weight * (counts == 0)
            selection[k] = int(np.argmax([available[ids].sum() - extra * rent
                                          for extra, _, ids in variants]))
            counts[variants[selection[k]][2]] += 1

    nodes = peaks.tolist()
    links = []
    for k, (i, j) in enumerate(edges):
        mid = options[k][selection[k]][1]
        if mid is not None:
            links.append([i, len(nodes)])
            i = len(nodes)
            nodes.append(mid.tolist())
        links.append([i, j])
    return nodes, links, counts > 0


def bend_before_branching(points, weight, nodes, links, served, target):
    """Compare a small change of alignment to building a separate feeder.

    Aim at the near edge of an unserved cell's walking radius. A bend can
    serve several cells. Count gains and losses across both legs together
    and charge the bend only for the extra track it requires.
    """
    deficit = target * weight.sum() - weight[served].sum()
    if deficit <= 0:
        return
    spatial = cKDTree(points)
    counts = np.zeros(len(points), dtype=int)
    segments = []
    for i, j in links:
        a, b = np.array(nodes[i]), np.array(nodes[j])
        length = math.dist(a, b)
        local = spatial.query_ball_point((a + b) / 2, length / 2 + 2.0)
        ids = np.asarray(sorted(local), dtype=int)
        near = line_distances(points[ids], a, b) <= 0.999
        counts[ids[near]] += 1
        segments.append((length, i, j, ids, near))

    links.clear()
    cost_per_km = 5.0 * np.quantile(weight, 0.85)
    for length, i, j, ids, previous in sorted(segments, reverse=True):
        if deficit > 0 and length > 1.0:
            a, b = np.array(nodes[i]), np.array(nodes[j])
            local = points[ids]
            t = (local - a) @ (b - a) / length ** 2
            foot = a + t[:, None] * (b - a)
            gap = np.linalg.norm(local - foot, axis=1)
            possible = np.flatnonzero((counts[ids] == 0) & (gap > 0.999)
                                      & (gap < 1.85) & (t > 0.04) & (t < 0.96))
            counts[ids[previous]] -= 1
            marginal = weight[ids] * (counts[ids] == 0)
            old = marginal[previous].sum()
            best, chosen = 0.0, None
            for k in possible:
                joint = local[k] + (foot[k] - local[k]) * (0.998 / gap[k])
                extra = math.dist(a, joint) + math.dist(joint, b) - length
                if extra > 0.018 * length:
                    continue
                near = np.minimum(line_distances(local, a, joint),
                                  line_distances(local, joint, b)) <= 0.999
                gain = marginal[near].sum() - old
                value = min(gain, deficit) - cost_per_km * extra
                if value > best:
                    best, chosen = value, (joint, near, gain)
            if chosen is not None:
                joint, previous, gain = chosen
                deficit -= gain
                links.append([i, len(nodes)])
                i = len(nodes)
                nodes.append(joint.tolist())
            counts[ids[previous]] += 1
        links.append([i, j])
    served[:] = counts > 0


def stations(points):
    """Cell centres and two-circle intersections are candidate branch termini."""
    pairs = cKDTree(points).query_pairs(1.995, output_type='ndarray')
    a, b = points[pairs[:, 0]], points[pairs[:, 1]]
    half = (b - a) / 2
    half2 = np.einsum('ij,ij->i', half, half)
    offset = np.sqrt(0.998 ** 2 / np.maximum(half2, 1e-10) - 1)[:, None]
    side = offset * np.column_stack((-half[:, 1], half[:, 0]))
    return np.vstack((points, (a + b) / 2 + side, (a + b) / 2 - side)).clip(-30.4, 30.4)


def extend(points, weight, nodes, links, served, target):
    """Grow from the nearest interior point and split that track at the junction."""
    remaining = ~served
    goal = (1 - target) * weight.sum()
    if weight[remaining].sum() <= goal:
        return
    initial = np.flatnonzero(remaining)
    candidates = stations(points[initial])
    cells = len(initial)
    walking_radius = 0.999
    neighborhood = cKDTree(candidates).sparse_distance_matrix(
        cKDTree(points), 0.9994, output_type='coo_matrix')
    incidence = csr_matrix((np.ones(neighborhood.nnz), (neighborhood.row, neighborhood.col)),
                           shape=neighborhood.shape)
    nearest = np.full(len(candidates), np.inf)
    anchor = np.zeros(len(candidates), dtype=int)
    feet = np.zeros_like(candidates)
    # An old link can split again. Store positions on its original segment.
    segments = list(links)
    cuts = [[] for _ in links]

    def add_segment(idx):
        i, j = segments[idx]
        a = np.array(nodes[i])
        vector = np.array(nodes[j]) - a
        t = ((candidates - a) @ vector) / max(1e-12, vector @ vector)
        feet_here = a + t.clip(0, 1)[:, None] * vector
        distance = np.linalg.norm(candidates - feet_here, axis=1)
        better = distance < nearest
        feet[better] = feet_here[better]
        nearest[better] = distance[better]
        anchor[better] = idx

    for idx in range(len(segments)):
        add_segment(idx)
    for _ in range(len(points)):
        if weight[remaining].sum() <= goal:
            break
        gain = incidence @ (weight * remaining)
        # A branch aimed at one cell can end at the edge of its walking
        # radius. The other candidates already lie between pairs of cells.
        value = gain / (nearest + 0.12)
        gain[:cells] = weight[initial] * remaining[initial]
        spur_length = np.maximum(0, nearest[:cells] - walking_radius)
        value[:cells] = gain[:cells] / (spur_length + 0.06)
        shortlist = np.argpartition(-value, min(45, len(value) - 1))[:46]
        best = 0
        choice = None
        for k in shortlist:
            if gain[k] <= 0:
                continue
            a, b = feet[k], candidates[k]
            if k < cells:
                b = b + (a - b) * min(1, walking_radius / max(nearest[k], 1e-12))
            # Count residents along the whole spur, including its midpoint.
            near = line_distances(points, a, b) <= 0.999
            benefit = weight[remaining & near].sum() / (math.dist(a, b) + 0.06)
            if benefit > best:
                choice, best = k, benefit
                end = b
                newly_served = near
        if choice is None:
            break
        idx = anchor[choice]
        i, j = segments[idx]
        start = feet[choice]
        if math.dist(start, nodes[i]) < 1e-7:
            root = i
        elif math.dist(start, nodes[j]) < 1e-7:
            root = j
        else:
            root = len(nodes)
            nodes.append(start.tolist())
            cuts[idx].append((math.dist(nodes[i], start), root))
        if math.dist(start, end) > 1e-8:
            segments.append((root, len(nodes)))
            nodes.append(end.tolist())
            cuts.append([])
            add_segment(len(segments) - 1)
        remaining[newly_served] = False

    links.clear()
    for (i, j), extra in zip(segments, cuts):
        for _, k in sorted(extra):
            links.append([i, k])
            i = k
        links.append([i, j])


def trim(points, weight, nodes, links, fixed, target):
    """Move junctions and termini inward without losing required coverage."""
    xy = np.array(nodes)
    neighbors = [[] for _ in nodes]
    counts = np.zeros(len(points), dtype=int)
    for i, j in links:
        neighbors[i].append(j)
        neighbors[j].append(i)
        counts += line_distances(points, xy[i], xy[j]) <= 0.999
    slack = weight[counts > 0].sum() - target * weight.sum()
    tree = cKDTree(points)
    for sweep in range(3):
        order = list(range(fixed, len(nodes)))
        if sweep % 2 == 0:
            order.reverse()
        for i in order:
            a = xy[i].copy()
            ends = xy[neighbors[i]]
            distances = np.linalg.norm(ends - a, axis=1)
            if len(ends) == 0 or distances.min() < 1e-6:
                continue
            # For two track sections the nearest point on the chord is the
            # shortest route. At a fork, follow the sum of the unit vectors.
            if len(ends) == 1:
                destination = ends[0]
            elif len(ends) == 2:
                axis = ends[1] - ends[0]
                t = (a - ends[0]) @ axis / max(axis @ axis, 1e-9)
                destination = ends[0] + np.clip(t, 0.001, 0.999) * axis
            else:
                direction = ((ends - a) / distances[:, None]).sum(axis=0)
                destination = a + direction * distances.min() * 0.45
            delta = destination - a
            if np.linalg.norm(delta) < 1e-5:
                continue
            ids = np.array(tree.query_ball_point(a, distances.max() + 1.1), dtype=int)
            local = points[ids]
            before = counts[ids].copy()
            base = before.copy()
            for b in ends:
                base -= line_distances(local, a, b) <= 0.999
            value = weight[ids]
            budget = slack - value[before > 0].sum()
            for fraction in (0.9999, 0.82, 0.66, 0.5, 0.35, 0.2, 0.1, 0.05, 0.015):
                trial = np.clip(a + fraction * delta, -30.4, 30.4)
                if np.linalg.norm(ends - trial, axis=1).sum() >= distances.sum():
                    continue
                after = base.copy()
                for b in ends:
                    after += line_distances(local, trial, b) <= 0.999
                margin = budget + value[after > 0].sum()
                if margin >= 0:
                    xy[i], counts[ids], slack = trial, after, margin
                    break
    return xy.tolist()


def tighten(points, nodes, links, fixed):
    """Pull the network taut while keeping every covered cell within reach.

    For each cell, freeze its projection fraction on the current nearest link.
    This makes the distance constraints convex for one round. Reprojecting
    between rounds lets the contact slide along the track.
    """
    xy = np.asarray(nodes)
    left, right = np.array(links).T
    free = xy[fixed:]
    if not len(free):
        return nodes
    spatial = cKDTree(points)
    for _ in range(3):
        gap = np.ones(len(points))
        anchor = np.full(len(points), -1)
        fraction = np.zeros(len(points))
        for k, (i, j) in enumerate(links):
            a, b = xy[i], xy[j]
            ids = np.array(spatial.query_ball_point((a+b)/2, math.dist(a, b)/2+1.01), dtype=int)
            diff = points[ids] - a
            axis = b - a
            t = np.clip((diff @ axis) / max(axis @ axis, 1e-12), 0, 1)
            delta = diff - t[:, None] * axis
            dist = np.einsum('ij,ij->i', delta, delta)
            closer = dist < gap[ids]
            selected = ids[closer]
            gap[selected] = dist[closer]
            anchor[selected] = k
            fraction[selected] = t[closer]
        near = np.flatnonzero(gap <= 0.9993)
        rows = np.arange(len(near))
        k = anchor[near]
        t = fraction[near]
        contact = csr_matrix((np.r_[1-t, t], (np.r_[rows, rows], np.r_[left[k], right[k]])),
                             shape=(len(near), len(xy)))
        local = points[near]
        incidence = csr_matrix((np.repeat([1., -1.], len(left)),
                                (np.tile(np.arange(len(left)), 2), np.r_[left, right])),
                               shape=(len(left), len(xy)))
        trial = xy.copy()

        def objective(x):
            trial[fixed:] = x.reshape(-1, 2)
            edges = incidence @ trial
            lengths = np.sqrt(np.einsum('ij,ij->i', edges, edges) + 1e-9)
            diff = contact @ trial - local
            excess = np.maximum(np.einsum('ij,ij->i', diff, diff) - 0.9975, 0.)
            cost = lengths.sum() + penalty * (excess @ excess)
            force = incidence.T @ (edges / lengths[:, None])
            force += contact.T @ ((4 * penalty * excess)[:, None] * diff)
            return cost, force[fixed:].ravel()

        old = np.linalg.norm(xy[left] - xy[right], axis=1).sum()
        x = free.ravel()
        bounds = list(zip(np.maximum(-30.4, x-0.42), np.minimum(30.4, x+0.42)))
        for penalty in (15, 300, 4200):
            result = minimize(objective, x, jac=True, method='L-BFGS-B', bounds=bounds,
                              options={'maxiter': 120, 'maxcor': 7, 'ftol': 1e-11})
            x = result.x
        change = x.reshape(-1, 2) - free
        for portion in (1, 0.85, 0.6, 0.4, 0.2, 0.1):
            trial[fixed:] = free + portion * change
            residual = contact @ trial - local
            if np.any(np.einsum('ij,ij->i', residual, residual) > 0.9993):
                continue
            if np.linalg.norm(trial[left] - trial[right], axis=1).sum() < old:
                free[:] = trial[fixed:]
            break
    return xy.tolist()


def share_stems(points, nodes, links, fixed):
    """Let two routes leave a hub together before they diverge.

    A short step on the bisector helps if the angle is under 120 degrees.
    Only test the cells that lose their last line when removing both arms.
    """
    xy = list(np.asarray(nodes))
    network = nx.Graph()
    network.add_nodes_from(range(len(xy)))
    covered = np.zeros(len(points), dtype=int)

    def add(i, j):
        service = line_distances(points, xy[i], xy[j]) <= 0.9993
        network.add_edge(i, j, service=service)
        covered[:] += service

    for i, j in links:
        add(i, j)

    for hub, start in enumerate(xy[:len(nodes)]):
        if hub >= fixed and network.degree(hub) <= 2:
            continue
        best_saving = 0.01
        best = None
        for i, j in combinations(network[hub], 2):
            a, b = xy[i], xy[j]
            da, db = math.dist(start, a), math.dist(start, b)
            if min(da, db) < 0.05:
                continue
            direction = (a - start) / da + (b - start) / db
            norm = np.linalg.norm(direction)
            if norm <= 1:
                continue
            remaining = covered - network[hub][i]['service'] - network[hub][j]['service']
            required = points[(covered > 0) & (remaining == 0)]
            for fraction in (0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0):
                stem = fraction * min(da, db)
                split = start + direction * (stem / norm)
                distances = math.dist(a, split), math.dist(b, split)
                saving = da + db - stem - sum(distances)
                if saving <= best_saving or min(distances) < 1e-7 or np.max(np.abs(split)) > 30.4:
                    continue
                nearest = np.minimum.reduce([line_distances(required, split, tip)
                                             for tip in (start, a, b)])
                if np.all(nearest <= 0.9993):
                    best_saving = saving
                    best = i, j, split
        if best is None:
            continue
        i, j, split = best
        for tip in (i, j):
            covered -= network[hub][tip]['service']
            network.remove_edge(hub, tip)
        junction = len(xy)
        xy.append(split)
        for tip in (hub, i, j):
            add(junction, tip)
    return np.asarray(xy).tolist(), list(network.edges())


def mean_detour(nodes, links, straight, pairs):
    # Explicit sparse edges preserve zero-length joins after tightening.
    a, b = np.array(links).T
    xy = np.asarray(nodes)
    length = np.linalg.norm(xy[a] - xy[b], axis=1)
    graph = csr_matrix((length, (a, b)), shape=(len(nodes), len(nodes)))
    routes = dijkstra(graph, directed=False, indices=np.arange(len(straight)))
    return np.mean(routes[pairs] / straight[pairs])


def cutoff_fraction(nodes, links, fixed):
    """Bound the fraction of track whose loss can disconnect two peaks."""
    graph = nx.Graph()
    graph.add_weighted_edges_from((i, j, math.dist(nodes[i], nodes[j])) for i, j in links)
    length = graph.size(weight='weight')
    # Collapse each redundant block to one vertex. Pruning the leaves of
    # this tree removes even a dangling loop connected by a single bridge.
    bridges = list(nx.bridges(graph))
    graph.remove_edges_from(bridges)
    block = {node: k for k, group in enumerate(nx.connected_components(graph))
             for node in group}
    tree = nx.Graph()
    tree.add_weighted_edges_from((block[i], block[j], math.dist(nodes[i], nodes[j]))
                                 for i, j in bridges)
    hubs = {block[i] for i in range(fixed)}
    while leaves := [i for i, degree in tree.degree if degree == 1 and i not in hubs]:
        tree.remove_nodes_from(leaves)
    return tree.size(weight='weight') / length


def finish_corridors(points, weight, peaks, edges, target, exposure, distances, pairs, bend):
    fixed = len(peaks)
    nodes, links, served = shape_corridors(points, weight, peaks, edges)
    if bend:
        bend_before_branching(points, weight, nodes, links, served, target)
    extend(points, weight, nodes, links, served, target)
    nodes = trim(points, weight, nodes, links, fixed, target)
    nodes = tighten(points, nodes, links, fixed)
    detour = mean_detour(nodes, links, distances, pairs)
    cutoff = cutoff_fraction(nodes, links, fixed)
    shared, edges = share_stems(points, nodes, links, fixed)
    if len(shared) > len(nodes):
        taut = tighten(points, shared, edges, fixed)
        for layout in (taut, shared):
            new_detour = mean_detour(layout, edges, distances, pairs)
            new_cutoff = cutoff_fraction(layout, edges, fixed)
            if (new_detour <= max(1.39, detour + 0.003)
                    and new_cutoff <= max(exposure, cutoff) + 0.012):
                nodes, links = layout, edges
                detour, cutoff = new_detour, new_cutoff
                break
    length = sum(math.dist(nodes[i], nodes[j]) for i, j in links)
    # The all-peaks bridge count is conservative. It includes branches
    # ending at remote peaks that may have no station. Give an overrun
    # less weight when the city already needs long single-track branches.
    bridge_price = 3 / (1 + 24 * exposure)
    cost = (length + 600 * max(0, detour - 1.39)
            + bridge_price * length * max(0, cutoff - exposure - 0.012))
    return cost, {'nodes': nodes, 'links': links, 'peaks': list(range(fixed))}


def solve(city):
    people = np.asarray(city['people'], dtype=float)
    points, weight = people[:, :2], people[:, 2]
    peaks = np.asarray(city['peaks'], dtype=float)
    urban = weight[weight > 1000].sum() / weight.sum()
    # Prefer dense, compact cities for deeper coverage. A more dispersed
    # population requires substantially longer feeders for each extra percent.
    cumulative = np.cumsum(np.sort(weight)[::-1]) / weight.sum()
    footprint = np.searchsorted(cumulative, 0.70) + 1
    compact = np.clip((950 - footprint) / 520, 0, 1)
    # The coverage cap grows with concentration. In sparse suburbs the
    # dominant cost is the length of redundant trunk routes.
    target = min(0.742 + 0.042 * compact, 0.12 + 0.68 * urban + 0.079 * compact)
    # In a wide, low-density catchment the last few percent need long
    # feeders. Keep the full target for dense cores and compact cities.
    radius = np.average(np.linalg.norm(points, axis=1), weights=weight)
    dense_share = weight[weight > 5000].sum() / weight.sum()
    spread = np.clip((radius - 14) / 3.5, 0, 1)
    peripheral = np.clip((0.72 - dense_share) / 0.40, 0, 1)
    # Long, dispersed catchments have fewer residents per kilometre near
    # the tips. Reduce the feeder budget gradually beyond the inner belt.
    outer = np.clip((radius - 17) / 2, 0, 1)
    wide = np.clip((footprint - 1050) / 400, 0, 1)
    floor = 0.625 - (0.105 * outer + 0.04 * wide) * peripheral
    target -= min(max(0, target - floor), 0.22 * spread * peripheral)
    exposure = np.clip(0.23 - 1.75 * (urban - 0.655), 0.012, 0.24)
    exposure = max(exposure, 0.065 * spread * peripheral)
    # Dispersed outer peaks in a narrow urban corridor can make full bypass
    # loops very long. Allow slightly more single-track ends in this case.
    distances = cdist(peaks, peaks)
    isolated = np.partition(distances, 1, axis=1)[:, 1].max()
    exposure = max(exposure, np.clip((isolated - 9) * 0.013, 0, 0.08))
    variants = backbone(peaks, exposure, points, weight)
    pairs = np.triu_indices(len(peaks), 1)
    # Compare finished layouts, since joining two branches can change which
    # alignment is shorter and can push a trip over the detour threshold.
    layouts = (finish_corridors(points, weight, peaks, edges, target, exposure,
                                distances, pairs, bend)
               for edges in variants for bend in (False, True))
    return min(layouts, key=lambda trial: trial[0])[1]


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as source:
        network = solve(json.load(source))
    with open(sys.argv[2], 'w', encoding='utf-8') as output:
        json.dump(network, output, allow_nan=False)
