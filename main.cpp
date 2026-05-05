/**
 * main.cpp — jw::graph usage showcase
 * Demonstrates the full API surface of graph.hpp
 */

#include "graph.hpp"

#include <cmath>
#include <format>
#include <iostream>
#include <print>

using namespace jw::graph;
using namespace jw::graph::algo;

// ── demo helpers ─────────────────────────────────────────────────────────────

static void separator(std::string_view title) {
    std::println("\n── {} {}", title, std::string(50 - title.size(), '─'));
}

// ── 1. Fluent builder + Dijkstra on an integer-weighted graph ────────────────

void demo_dijkstra() {
    separator("Dijkstra (integer weights, fluent builder)");

    DiGraph<std::string, int> g;
    g.add_vertex("S")
     .add_vertex("A").add_vertex("B").add_vertex("C").add_vertex("T")
     .add_edge("S", "A", 10)
     .add_edge("S", "B",  3)
     .add_edge("A", "T",  2)
     .add_edge("B", "A",  4)
     .add_edge("B", "C",  8)
     .add_edge("C", "T",  5);

    auto result = dijkstra(g, std::string{"S"});
    if (!result) {
        std::println(stderr, "Dijkstra error: {}", result.error());
        return;
    }

    for (auto& [v, d] : *result)
        std::println("  S → {:4s}  cost = {}", v, d);
}

// ── 2. Lazy BFS / DFS via coroutine generators, composed with std::views ─────

void demo_lazy_traversal() {
    separator("Lazy BFS + DFS (coroutine generators)");

    UndirGraph<int> g;
    for (int v : {1,2,3,4,5,6,7}) g.add_vertex(v);
    g.add_edge(1,2).add_edge(1,3)
     .add_edge(2,4).add_edge(2,5)
     .add_edge(3,6).add_edge(3,7);

    // BFS — take only first 4 vertices (short-circuits the coroutine)
    std::print("  BFS first-4: ");
    for (auto v : bfs(g, 1) | std::views::take(4))
        std::print("{} ", v);
    std::println();

    // DFS — filter even vertices
    std::print("  DFS evens:   ");
    for (auto v : dfs(g, 1) | std::views::filter([](int x){ return x % 2 == 0; }))
        std::print("{} ", v);
    std::println();
}

// ── 3. A* on a 2-D grid graph with Euclidean heuristic ───────────────────────

void demo_astar() {
    separator("A* on 2-D grid");

    using Pos = std::pair<int,int>;
    struct PosHash {
        std::size_t operator()(Pos p) const noexcept {
            return std::hash<long long>{}((long long)p.first << 32 | p.second);
        }
    };

    // 4×4 grid, blocked cells represented by simply not adding edges
    DiGraph<Pos, float, AdjListPolicy> g;
    const int N = 4;

    // blocked: (1,1), (1,2), (2,1)
    auto blocked = [](Pos p) {
        return (p == Pos{1,1}) || (p == Pos{1,2}) || (p == Pos{2,1});
    };

    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c)
            if (!blocked({r,c})) g.add_vertex({r,c});

    auto add_if_free = [&](Pos u, Pos v) {
        if (!blocked(u) && !blocked(v)) g.add_edge(u, v, 1.f);
    };

    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) {
            add_if_free({r,c},{r,c+1}); add_if_free({r,c},{r+1,c});
            add_if_free({r,c},{r,c-1}); add_if_free({r,c},{r-1,c});
        }

    auto euclidean = [](Pos a, Pos b) -> float {
        float dr = float(a.first  - b.first);
        float dc = float(a.second - b.second);
        return std::sqrt(dr*dr + dc*dc);
    };

    auto path = astar(g, Pos{0,0}, Pos{3,3}, euclidean);
    std::print("  Path ({},{}) → ({},{}):\n  ", 0,0, 3,3);
    if (path)
        for (auto [r,c] : *path) std::print("({},{}) ", r, c);
    else
        std::print("no path found");
    std::println();
}

// ── 4. Topological sort with cycle detection ─────────────────────────────────

void demo_topo() {
    separator("Topological sort");

    DiGraph<std::string, int> dag;
    dag.add_edge("wash",   "dry",    1)
       .add_edge("dry",    "fold",   1)
       .add_edge("buy",    "wash",   1)
       .add_edge("fold",   "store",  1);

    auto order = topo_sort(dag);
    std::print("  DAG order: ");
    if (order)
        for (auto& s : *order) std::print("{} → ", s);
    std::println("done");

    // now introduce a cycle
    DiGraph<std::string, int> cyclic;
    cyclic.add_edge("A","B",1).add_edge("B","C",1).add_edge("C","A",1);
    auto bad = topo_sort(cyclic);
    std::println("  Cyclic graph: {}", bad.error());
}

// ── 5. CSR (read-only) graph built from Builder ───────────────────────────────

void demo_csr() {
    separator("CSR storage (read-heavy workloads)");

    using CsrGraph = BasicGraph<int, float, CSRPolicy, true>;
    // CSRPolicy requires an explicit Builder — immutable after freeze
    CSRPolicy<int,float>::Builder b;
    b.add_vertex(0).add_vertex(1).add_vertex(2).add_vertex(3)
     .add_edge(0,1,1.f).add_edge(0,2,4.f)
     .add_edge(1,3,2.f).add_edge(2,3,1.f);

    auto storage = std::move(b).build();

    std::println("  CSR out-edges of 0:");
    for (auto [v,w] : storage.out_edges(0))
        std::println("    → {} (w={})", v, w);

    auto dist = dijkstra(storage, 0);
    if (dist)
        for (auto& [v,d] : *dist) std::println("  0→{}: {}", v, d);
}

// ─────────────────────────────────────────────────────────────────────────────

int main() {
    std::println("jw::graph — C++23 demo");
    demo_dijkstra();
    demo_lazy_traversal();
    demo_astar();
    demo_topo();
    demo_csr();
    std::println("\nAll demos complete.");
}
