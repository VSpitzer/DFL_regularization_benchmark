import time
import numpy as np
import json
import pickle
import copy
import sys


# Problem categories: instance i places vertex C at distance b = 10**(i-1) from the origin, i.e.
# categories c1, c2, c3 of the article are instances 1, 2, 3 (b = 1, 10, 100).


# X-vertex generalization (n_vertices = X): a regular X-gon, vertex k at angle 2 pi k / X, with the n_far vertices
# closest to the direction 2 pi / 3 (the direction of vertex B of the three-vertex problem) pushed out to distance
# b. As in the three-vertex problem, the far vertices are never optimal for the costs of the data but cost about b
# when chosen, and their normal cones spread to about half the plane as b grows. X = 3, n_far = 1 is the
# three-vertex problem (same vertex list, bit-identical).


class InstabilityProblem:
    def __init__(self, instance, n_vertices=3, n_far=1) -> None:
        self.b = 10**(instance-1)
        self.n_vertices = int(n_vertices)
        self.n_far = int(n_far)

    def base_vertices(self):
        if self.n_vertices == 3 and self.n_far == 1:
            return [[np.cos(0),np.sin(0)],[self.b*np.cos(2*np.pi/3),self.b*np.sin(2*np.pi/3)],[np.cos(4*np.pi/3),np.sin(4*np.pi/3)]]
        X = self.n_vertices
        ang = [2*np.pi*k/X for k in range(X)]
        dist = [abs((a - 2*np.pi/3 + np.pi) % (2*np.pi) - np.pi) for a in ang]
        far = set(sorted(range(X), key=lambda k: (dist[k], k))[:self.n_far])
        return [[(self.b if k in far else 1)*np.cos(a), (self.b if k in far else 1)*np.sin(a)] for k, a in enumerate(ang)]

    def solve(self, preds, data):
        theta, = data
        tab_vertex = self.base_vertices()
        sol_set = np.array([ rotate(theta,v) for v in tab_vertex])
        id_sol = np.argmax( np.dot(sol_set,preds))
        return sol_set[id_sol]

    def solve_batch(self, preds, theta):
        """Vectorized solve: preds (B, 2), theta (B,) -> (B, 2) float64, bit-identical to solve: the vertex sets
        are those of rotate (cached per angle, the angles being the fixed parameters of the data samples), the
        scores a batched matmul (same arithmetic as np.dot), ties to the first vertex as np.argmax."""
        if not hasattr(self, "_sets"):
            self._sets = {}
        preds = np.asarray(preds).reshape(-1, 2)
        theta = np.asarray(theta).reshape(-1)
        sets = np.empty((len(theta), self.n_vertices, 2))
        for k, t in enumerate(theta):                 # numpy scalars: rotate sees the caller's dtype (float32)
            key = (t.dtype.char, t.item())
            ss = self._sets.get(key)
            if ss is None:
                tab_vertex = self.base_vertices()
                ss = self._sets[key] = np.array([rotate(t, v) for v in tab_vertex])
            sets[k] = ss
        scores = np.matmul(sets, preds.astype(np.float64)[:, :, None])[..., 0]
        return sets[np.arange(len(sets)), np.argmax(scores, axis=1)]

    def get_vertex_solve(self, preds, data):
        theta, = data
        tab_vertex = [[np.cos(0),np.sin(0)],[self.b*np.cos(2*np.pi/3),self.b*np.sin(2*np.pi/3)],[np.cos(4*np.pi/3),np.sin(4*np.pi/3)]]
        sol_set = np.array([ rotate(theta,v) for v in tab_vertex])
        id_sol = np.argmax( np.dot(sol_set,preds))
        return id_sol

def rotate(theta,vec):
    return np.dot(np.array([[np.cos(theta),-np.sin(theta)],[np.cos(theta),np.sin(theta)]]),np.array(vec))

def generate_data(N):
    data = dict()
    tab_eps = (np.random.rand(N)*np.tan(np.pi*1./3)).tolist()
    tab_rot = (np.random.rand(N)*2*np.pi).tolist()

    data['inputs'] = [ [tab_rot[i]] for i in range(N)]
    data['outputs'] = [rotate(tab_rot[i],[tab_eps[i],-1]).tolist() for i in range(N)]
    data['params'] = [ [tab_rot[i]] for i in range(N)]
    with open('data/data_instability_problem.json', 'w') as f:
        json.dump(data, f)

# generate_data(300)
