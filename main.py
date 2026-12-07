import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from model import simulate_random_walk_with_drift, calculate_msd

plt.rcParams['font.family'] = 'Times New Roman'
font_title = {'family': 'Times New Roman', 'style': 'italic', 'weight': 'bold', 'size': 14}
font_labels = {'family': 'Times New Roman', 'style': 'italic', 'weight': 'bold', 'size': 12}

def exp1_msd_with_drift():
    print("--- Эксперимент 1: Влияние дрейфа на MSD ---", flush=True)
    N = 5000
    steps = 200
    drifts = [0.0, 0.5, 1.0]
    
    plt.figure(figsize=(8, 5))
    t = np.arange(steps + 1)
    
    for v in drifts:
        traj, _ = simulate_random_walk_with_drift(N, steps, drift=(v, 0.0), seed=42)
        msd = calculate_msd(traj)
        
        plt.plot(t, msd, label=f'Модель (v={v})', linewidth=2)
        msd_theory = 4 * 0.25 * t + (v * t)**2
        plt.plot(t, msd_theory, '--', alpha=0.5, color=plt.gca().lines[-1].get_color())

    plt.xlabel("Количество шагов (t)", fontdict=font_labels)
    plt.ylabel("Среднеквадратичное смещение <r²>", fontdict=font_labels)
    plt.title("Влияние дрейфа на закон диффузии", fontdict=font_title, pad=15)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/hw_msd_drift.png", dpi=200)
    plt.close()
    print("Сохранено: results/hw_msd_drift.png", flush=True)

def exp2_survival_time():
    print("\n--- Эксперимент 2: Время выхода на границу ---", flush=True)
    N = 5000
    steps = 1000
    radius = 30.0
    drift_values = np.linspace(0, 2.0, 5)
    mean_times = []
    
    for i, v in enumerate(drift_values):
        _, death_times = simulate_random_walk_with_drift(N, steps, drift=(v, 0.0), 
                                                         boundary_radius=radius, seed=42)
        actual_deaths = death_times[death_times != -1]
        if len(actual_deaths) > 0:
            mean_times.append(np.mean(actual_deaths))
        else:
            mean_times.append(steps)

    plt.figure(figsize=(8, 5))
    plt.plot(drift_values, mean_times, 'o-', color='#d62728', linewidth=2, markersize=8)
    plt.xlabel("Скорость дрейфа (v)", fontdict=font_labels)
    plt.ylabel("Среднее время достижения границы", fontdict=font_labels)
    plt.title(f"Зависимость времени жизни от дрейфа (R={radius})", fontdict=font_title, pad=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/hw_survival_time.png", dpi=200)
    plt.close()
    print("Сохранено: results/hw_survival_time.png", flush=True)

def exp3_obstacles_animation():
    print("\n--- Эксперимент 3: Хаотичные препятствия (2D анимация, светлый фон) ---", flush=True)
    N = 3000
    steps = 1500
    radius = 40.0
    
    size = 100
    obstacles = np.zeros((size, size), dtype=bool)
    np.random.seed(42)
    
    count = 0
    while count < 40:
        cx = np.random.randint(-30, 30)
        cy = np.random.randint(-30, 30)
        w = np.random.randint(3, 7)
        h = np.random.randint(3, 7)
        if np.sqrt(cx**2 + cy**2) + max(w, h) < radius - 2:
            idx_x = cx + size//2
            idx_y = cy + size//2
            obstacles[idx_x:idx_x+w, idx_y:idx_y+h] = True
            count += 1

    traj, death_times = simulate_random_walk_with_drift(N, steps, dim=2, drift=(0.05, 0.0), 
                                                        boundary_radius=radius, obstacles_2d=obstacles, 
                                                        random_scale=0.8, seed=42)
    
    # СВЕТЛАЯ ТЕМА
    fig, ax = plt.subplots(figsize=(8, 8), facecolor='white')
    ax.set_facecolor('white')
    
    # Препятствия - серо-голубые на белом фоне
    cmap_obstacles = ListedColormap(['#00000000', '#4a90e2']) 
    
    # Берем каждый 4-й шаг для плавности (375 кадров)
    step_indices = range(0, steps, 4)
    
    def update(frame_idx):
        ax.clear()
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        
        ax.imshow(obstacles.T, cmap=cmap_obstacles, 
                  extent=[-size//2, size//2, -size//2, size//2], 
                  origin='lower', alpha=0.3)
                  
        ax.add_patch(plt.Circle((0, 0), radius, color='black', fill=False, linestyle='--', linewidth=1.5, alpha=0.5))
        ax.set_xlim(-radius*1.1, radius*1.1)
        ax.set_ylim(-radius*1.1, radius*1.1)
        ax.set_aspect('equal')
        ax.axis('off')
        
        step = step_indices[frame_idx]
        pos = traj[step]
        
        alive_mask = (death_times == -1) | (death_times > step)
        dead_mask = (death_times != -1) & (death_times <= step)
        
        # Темно-синие частицы с градиентом (viridis) для контраста на белом
        if np.any(alive_mask):
            distances = np.linalg.norm(pos[alive_mask], axis=1)
            ax.scatter(pos[alive_mask, 0], pos[alive_mask, 1], s=5, 
                       c=distances, cmap='viridis', alpha=0.8, edgecolors='none')
                       
        # Поглощенные - красные крестики
        if np.any(dead_mask):
            ax.scatter(pos[dead_mask, 0], pos[dead_mask, 1], s=10, alpha=0.9, c='#d62728', marker='x')
            
        ax.set_title(f"Обтекание препятствий (Шаг: {step})", fontdict=font_title, color='black', pad=15)
        return ax,
    
    print("Рендеринг 2D анимации (светлый фон)...", flush=True)
    anim = FuncAnimation(fig, update, frames=len(step_indices), interval=30, blit=False)
    anim.save("results/hw_obstacles_chaotic.gif", writer=PillowWriter(fps=30))
    plt.close()
    print("Сохранено: results/hw_obstacles_chaotic.gif", flush=True)

def exp4_3d_with_obstacles():
    print("\n--- Эксперимент 4: 3D визуализация (4 полных этапа) ---", flush=True)
    N = 2000
    steps = 1500
    radius = 25.0
    
    np.random.seed(42)
    obstacles_3d = []
    for _ in range(15):
        center = (np.random.uniform(-12, 12), np.random.uniform(-12, 12), np.random.uniform(-12, 12))
        r = np.random.uniform(2, 4)
        obstacles_3d.append((center, r))
    
    traj, _ = simulate_random_walk_with_drift(N, steps, dim=3, drift=(0.0, 0.0, 0.0), 
                                              boundary_radius=radius, obstacles_3d=obstacles_3d, 
                                              random_scale=0.8, seed=42)
    
    fig = plt.figure(figsize=(16, 12), facecolor='white')
    snapshot_steps = [0, 500, 1000, 1499]
    
    for i, step in enumerate(snapshot_steps):
        ax = fig.add_subplot(2, 2, i+1, projection='3d')
        ax.set_facecolor('white')
        ax.set_axis_off()
        
        for center, r in obstacles_3d:
            ax.scatter(center[0], center[1], center[2], s=r*300, c='#ff007f', alpha=0.2, edgecolors='none')
            ax.scatter(center[0], center[1], center[2], s=r*100, c='#ff007f', alpha=0.6, edgecolors='none')
        
        pos = traj[step]
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=2, c='#0033cc', alpha=0.6, edgecolors='none')
        
        u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
        x_sphere = radius * np.cos(u)*np.sin(v)
        y_sphere = radius * np.sin(u)*np.sin(v)
        z_sphere = radius * np.cos(v)
        ax.plot_surface(x_sphere, y_sphere, z_sphere, color='#00e5ff', alpha=0.05, linewidth=0)
        
        ax.set_title(f"Шаг {step}", fontdict=font_title, color='black')
        ax.set_xlim(-radius, radius)
        ax.set_ylim(-radius, radius)
        ax.set_zlim(-radius, radius)
        ax.view_init(elev=25, azim=45)
    
    plt.tight_layout()
    plt.savefig("results/hw_3d_obstacles.png", dpi=150, facecolor='white')
    plt.close()
    print("Сохранено: results/hw_3d_obstacles.png", flush=True)

def exp5_3d_animation():
    print("\n--- Эксперимент 5: 3D Анимация (1500 шагов) ---", flush=True)
    N = 2000
    steps = 1500 # Увеличили до 1500!
    radius = 25.0
    
    np.random.seed(42)
    obstacles_3d = []
    for _ in range(12):
        center = (np.random.uniform(-12, 12), np.random.uniform(-12, 12), np.random.uniform(-12, 12))
        r = np.random.uniform(2, 4)
        obstacles_3d.append((center, r))
        
    traj, _ = simulate_random_walk_with_drift(N, steps, dim=3, drift=(0.0, 0.0, 0.0), 
                                              boundary_radius=radius, obstacles_3d=obstacles_3d, 
                                              random_scale=0.8, seed=42)
    
    fig = plt.figure(figsize=(8, 8), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('white')
    ax.set_axis_off()
    
    # Берем каждый 10-й шаг, чтобы анимация не рендерилась вечность (150 кадров)
    step_indices = list(range(0, steps, 10)) 
    total_frames = len(step_indices)
    
    def update(frame_idx):
        ax.clear()
        ax.set_facecolor('white')
        ax.set_axis_off()
        
        # Плавное вращение
        azim = (frame_idx / total_frames) * 360
        ax.view_init(elev=20, azim=azim)
        
        for center, r in obstacles_3d:
            ax.scatter(center[0], center[1], center[2], s=r*300, c='#ff007f', alpha=0.2, edgecolors='none')
            ax.scatter(center[0], center[1], center[2], s=r*80, c='#ff007f', alpha=0.6, edgecolors='none')
        
        u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:15j]
        x_sphere = radius * np.cos(u)*np.sin(v)
        y_sphere = radius * np.sin(u)*np.sin(v)
        z_sphere = radius * np.cos(v)
        ax.plot_surface(x_sphere, y_sphere, z_sphere, color='#00e5ff', alpha=0.05, linewidth=0)
        
        step = step_indices[frame_idx]
        pos = traj[step]
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=2.5, c='#0033cc', alpha=0.6, edgecolors='none')
        
        ax.set_title(f"3D Диффузия (Шаг {step})", fontdict=font_title, color='black')
        ax.set_xlim(-radius, radius)
        ax.set_ylim(-radius, radius)
        ax.set_zlim(-radius, radius)
        return ax,
    
    print("Рендеринг 3D анимации... (Это займет около 2-3 минут)", flush=True)
    anim = FuncAnimation(fig, update, frames=total_frames, interval=40, blit=False)
    anim.save("results/hw_3d_animation.gif", writer=PillowWriter(fps=25))
    plt.close()
    print("Сохранено: results/hw_3d_animation.gif", flush=True)

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    print("=== ЗАПУСК ЭКСПЕРИМЕНТОВ ДЛЯ ДЗ ===", flush=True)
    exp1_msd_with_drift()
    exp2_survival_time()
    exp3_obstacles_animation()
    exp4_3d_with_obstacles()
    exp5_3d_animation()
    print("\n=== ВСЕ ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ! ===", flush=True)