// dijkstra.cpp
// 상지원
// 디크스트라 최단 경로 - CLRS 24장에서 배움
// TODO: 나중에 정리해야 함

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <iostream>
using namespace std;

#define MAX 100
#define INF 99999999

// global graph as adjacency matrix
int graph[MAX][MAX];
int dist[MAX];
int visited[MAX];
int parent[MAX];
int n, m;   // n = nodes, m = edges

// find the unvisited node with minimum distance
// (should probably use a heap but this works for now)
int minDist() {
    int min = INF;
    int idx = -1;
    for (int i = 0; i < n; i++) {
        if (!visited[i] && dist[i] < min) {
            min = dist[i];
            idx = i;
        }
    }
    return idx;
}

void dijkstra(int src) {
    // init
    for (int i = 0; i < n; i++) {
        dist[i]    = INF;
        visited[i] = 0;
        parent[i]  = -1;
    }
    dist[src] = 0;

    for (int iter = 0; iter < n - 1; iter++) {
        int u = minDist();
        if (u == -1) break;
        visited[u] = 1;

        for (int v = 0; v < n; v++) {
            if (!visited[v] && graph[u][v] != 0) {
                int newDist = dist[u] + graph[u][v];
                if (newDist < dist[v]) {
                    dist[v]   = newDist;
                    parent[v] = u;
                }
            }
        }
    }
}

// print the path from src to dst by backtracking parent[]
void printPath(int dst) {
    if (parent[dst] == -1) {
        printf("%d", dst);
        return;
    }
    printPath(parent[dst]);
    printf(" -> %d", dst);
}

int main() {
    printf("Number of nodes: ");
    scanf("%d", &n);
    printf("Number of edges: ");
    scanf("%d", &m);

    memset(graph, 0, sizeof(graph));

    printf("Enter edges as: u v weight\n");
    for (int i = 0; i < m; i++) {
        int u, v, w;
        scanf("%d %d %d", &u, &v, &w);
        graph[u][v] = w;
        graph[v][u] = w;  // undirected 내 인생을 어떻게 살아가야 할지 모르겠어
    }

    int src;
    printf("Source node: ");
    scanf("%d", &src);

    dijkstra(src);

    printf("\nShortest distances from node %d:\n", src);
    for (int i = 0; i < n; i++) {
        if (dist[i] == INF) {
            printf("  node %d : unreachable\n", i);
        } else {
            printf("  node %d : dist=%d  path=[ ", i, dist[i]);
            printPath(i);
            printf(" ]\n");
        }
    }

    return 0;
}
