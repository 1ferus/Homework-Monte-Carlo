import numpy as np

def simulate_random_walk_with_drift(N, steps, dim=2, drift=None, boundary_radius=None, 
                                    obstacles_2d=None, obstacles_3d=None, random_scale=1.0, seed=None):
    if seed is not None:
        np.random.seed(seed)
        
    if drift is None:
        drift = tuple([0.0] * dim)
    
    trajectories = np.zeros((steps + 1, N, dim), dtype=np.float32)
    death_times = np.full(N, -1, dtype=np.int32)
    active = np.ones(N, dtype=bool)
    
    random_moves = np.random.randint(0, 2 * dim, size=(steps, N))
    
    deltas = np.zeros((steps, N, dim), dtype=np.float32)
    for d in range(dim):
        deltas[:, :, d] = np.where(random_moves == 2*d, 1, 
                                   np.where(random_moves == 2*d + 1, -1, 0))
    
    # Масштабируем случайные шаги для эффекта "плавности"
    deltas *= random_scale

    for step in range(1, steps + 1):
        for d in range(dim):
            new_pos = trajectories[step - 1, :, d] + deltas[step - 1, :, d] + drift[d]
            trajectories[step, :, d] = np.where(active, new_pos, trajectories[step - 1, :, d])
        
        # Проверка столкновения с 2D препятствиями
        if obstacles_2d is not None and dim == 2:
            x_idx = np.round(trajectories[step, :, 0]).astype(int) + obstacles_2d.shape[0]//2
            y_idx = np.round(trajectories[step, :, 1]).astype(int) + obstacles_2d.shape[1]//2
            valid = (x_idx >= 0) & (x_idx < obstacles_2d.shape[0]) & (y_idx >= 0) & (y_idx < obstacles_2d.shape[1])
            hit = np.zeros(N, dtype=bool)
            hit[valid] = obstacles_2d[x_idx[valid], y_idx[valid]]
            trajectories[step, hit, 0] = trajectories[step - 1, hit, 0]
            trajectories[step, hit, 1] = trajectories[step - 1, hit, 1]

        # Проверка столкновения с 3D препятствиями (сферы)
        if obstacles_3d is not None and dim == 3:
            for center, radius in obstacles_3d:
                center = np.array(center)
                dist = np.linalg.norm(trajectories[step] - center, axis=1)
                hit = dist < radius
                # Откатываем шаг для тех, кто внутри сферы
                trajectories[step, hit] = trajectories[step - 1, hit]

        # Проверка на поглощение внешней границей
        if boundary_radius is not None:
            distances = np.linalg.norm(trajectories[step], axis=1)
            newly_dead = active & (distances >= boundary_radius)
            death_times[newly_dead] = step
            active[newly_dead] = False
            
    return trajectories, death_times

def calculate_msd(trajectories):
    return np.mean(np.sum(trajectories**2, axis=2), axis=1)

def get_theoretical_gaussian(x_edges, y_edges, steps, step_size=1.0):
    D = (step_size**2) / 2.0
    variance = 2 * D * steps
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    X, Y = np.meshgrid(x_centers, y_centers)
    Z = (1.0 / (2 * np.pi * variance)) * np.exp(-(X**2 + Y**2) / (2 * variance))
    return Z