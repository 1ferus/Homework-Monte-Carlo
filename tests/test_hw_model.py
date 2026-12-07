import numpy as np
import pytest
from model import simulate_random_walk_with_drift, calculate_msd

# --- БАЗОВЫЕ ТЕСТЫ (из ЛР3) ---

def test_shapes():
    N = 100
    steps = 50
    traj, _ = simulate_random_walk_with_drift(N, steps)
    assert traj.shape == (steps + 1, N, 2)
    
    msd = calculate_msd(traj)
    assert msd.shape == (steps + 1,)

def test_start_position():
    traj, _ = simulate_random_walk_with_drift(N=10, steps=10)
    start_positions = traj[0]
    assert np.all(start_positions == 0)

def test_seed_reproducibility():
    traj1, _ = simulate_random_walk_with_drift(N=100, steps=10, seed=42)
    traj2, _ = simulate_random_walk_with_drift(N=100, steps=10, seed=42)
    assert np.array_equal(traj1, traj2)

def test_msd_growth():
    traj, _ = simulate_random_walk_with_drift(N=10000, steps=100, seed=1)
    msd = calculate_msd(traj)
    assert 90 <= msd[100] <= 110
    assert 40 <= msd[50] <= 60

def test_step_displacement():
    traj, _ = simulate_random_walk_with_drift(N=1, steps=10, seed=42)
    assert not np.array_equal(traj[0], traj[-1])

# --- НОВЫЕ ТЕСТЫ (для ДЗ) ---

def test_drift_moves_particles():
    """Проверяет, что дрейф сдвигает облако частиц в заданном направлении."""
    traj, _ = simulate_random_walk_with_drift(N=100, steps=50, dim=2, drift=(2.0, 0.0), seed=42)
    mean_x = np.mean(traj[-1, :, 0])
    assert mean_x > 50 

def test_boundary_kills_particles():
    """Проверяет, что при наличии границы частицы погибают."""
    traj, death_times = simulate_random_walk_with_drift(N=100, steps=100, dim=2, drift=(1.0, 0.0), boundary_radius=10.0, seed=42)
    assert np.any(death_times != -1)

def test_obstacles_stop_particles():
    """Проверяет, что частицы не могут пройти сквозь стену."""
    obstacles = np.zeros((20, 20), dtype=bool)
    obstacles[13:16, :] = True # Стена на пути (x от 3 до 5)
    
    traj, _ = simulate_random_walk_with_drift(N=1, steps=20, dim=2, drift=(1.0, 0.0), obstacles_2d=obstacles, seed=42)
    assert traj[-1, 0, 0] < 5