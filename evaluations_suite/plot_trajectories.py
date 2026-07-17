import os
import json
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 16, 
    'axes.labelsize': 18, 
    'xtick.labelsize': 14, 
    'ytick.labelsize': 14, 
    'legend.fontsize': 11,
    'lines.linewidth': 2.0
})
import matplotlib.patches as patches
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import VecFrameStack

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.append(PROJECT_ROOT)

from ur3_push_rl_sb3.make_envs import make_warp_env

def load_policy(eval_path, algorithm):
    config_path = os.path.join(eval_path, "logs", "config.txt")
    with open(config_path, "r") as f:
        train_config = json.load(f)

    _, eval_env = make_warp_env(
        num_train=1,
        max_episode_steps=train_config.get("maxEpisodeSteps", 100),
        sparse_reward=bool(train_config.get("sparseReward", 0)),
        ee_to_obj_reward_scale=0.0,
        action_scaling_factor=train_config.get("actionScalingFactor", 0.05),
        n_substeps=train_config.get("numSimSteps", 120),
        seed=42,
        torque_penalty_scale=train_config.get("torquePenaltyScale", 0.001),
        action_rate_penalty_scale=train_config.get("actionRatePenaltyScale", 0.05),
        success_bonus=train_config.get("successBonus", 0.0),
        early_termination_on_success=0,
        randomize_initial_joints=bool(train_config.get("randomizeInitialJoints", 0)),
        manipulability_reward_scale=train_config.get("manipulabilityRewardScale", 0.01),
        manipulability_metric=train_config.get("manipulabilityMetric", "yoshikawa")
    )
    
    warp_wenv = eval_env
    num_stacked = train_config.get("numStackedObs", 4)
    if num_stacked > 1:
        eval_env = VecFrameStack(eval_env, n_stack=num_stacked)

    model_path = os.path.join(eval_path, "evaluation", "best_model")
    if not os.path.exists(model_path + ".zip"):
        model_path = os.path.join(eval_path, "best_model")
        
    if algorithm.lower() == "sac":
        model = SAC.load(model_path, env=eval_env)
    else:
        model = PPO.load(model_path, env=eval_env)
        
    return model, eval_env, warp_wenv

def extract_trajectory(model, eval_env, warp_wenv, init_obj_pos, init_target_pos):
    class PositionSampler:
        def __init__(self, obj_pos, target_pos):
            self.call_count = 0
            self.obj = np.array(obj_pos)
            self.tgt = np.array(target_pos)
            
        def __call__(self, ref_xy, min_dist):
            is_target = (self.call_count % 2) == 1
            self.call_count += 1
            if is_target:
                return self.tgt
            else:
                return self.obj

    warp_wenv._wenv._sample_xy_away_from = PositionSampler(init_obj_pos, init_target_pos)
    
    obs = eval_env.reset()
    ee_traj = []
    obj_traj = []
    torque_traj = []
    action_traj = []
    yosh_traj = []
    
    ee_pos = warp_wenv._wenv._d_gpu.site_xpos.numpy()[0, warp_wenv._wenv._ee_site_id, :2].copy()
    obj_pos = warp_wenv._wenv._d_gpu.site_xpos.numpy()[0, warp_wenv._wenv._obj_site_id, :2].copy()
    target_pos = warp_wenv._wenv._target_xypos[0].copy()
    
    ee_traj.append(ee_pos)
    obj_traj.append(obj_pos)
    torque_traj.append(0.0)
    
    # Calculate initial yoshikawa
    xaxis = warp_wenv._wenv._d_gpu.xaxis.numpy()[0, :6]
    xanchor = warp_wenv._wenv._d_gpu.xanchor.numpy()[0, :6]
    init_site_xpos = warp_wenv._wenv._d_gpu.site_xpos.numpy()[0]
    init_ee_pos_3d = init_site_xpos[warp_wenv._wenv._ee_site_id]
    r_vec = init_ee_pos_3d - xanchor
    J_cols = np.cross(xaxis, r_vec)
    J = J_cols.T 
    JJT = J @ J.T
    det = np.linalg.det(JJT)
    w = np.sqrt(max(0.0, det))
    yosh_traj.append(w)
    
    for _ in range(100):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, dones, infos = eval_env.step(action)
        action_traj.append(action[0].copy())
        
        if dones[0]:
            break
            
        ee_pos = warp_wenv._wenv._d_gpu.site_xpos.numpy()[0, warp_wenv._wenv._ee_site_id, :2].copy()
        obj_pos = warp_wenv._wenv._d_gpu.site_xpos.numpy()[0, warp_wenv._wenv._obj_site_id, :2].copy()
        
        qfrc = warp_wenv._wenv._d_gpu.qfrc_actuator.numpy()[0, :6]
        torque_sum = np.sum(np.abs(qfrc))
        
        xaxis = warp_wenv._wenv._d_gpu.xaxis.numpy()[0, :6]
        xanchor = warp_wenv._wenv._d_gpu.xanchor.numpy()[0, :6]
        site_xpos = warp_wenv._wenv._d_gpu.site_xpos.numpy()[0]
        ee_pos_3d = site_xpos[warp_wenv._wenv._ee_site_id]
        r_vec = ee_pos_3d - xanchor
        J_cols = np.cross(xaxis, r_vec)
        J = J_cols.T 
        JJT = J @ J.T
        det = np.linalg.det(JJT)
        w = np.sqrt(max(0.0, det))
        
        ee_traj.append(ee_pos)
        obj_traj.append(obj_pos)
        torque_traj.append(torque_sum)
        yosh_traj.append(w)
            
    final_dist = np.linalg.norm(obj_traj[-1] - target_pos)
    return np.array(ee_traj), np.array(obj_traj), target_pos, np.array(torque_traj), final_dist, np.array(action_traj), np.array(yosh_traj)

if __name__ == "__main__":
    base_data_path = os.path.join(PROJECT_ROOT, "pretrained_models")
    data_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(data_cache_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    scenarios = [
        {"name": "cenario_1_direto", "obj": [0.30, 0.0], "tgt": [0.45, 0.0]},
        {"name": "cenario_2_lateral", "obj": [0.30, -0.2], "tgt": [0.45, 0.15]},
        {"name": "cenario_3_reverso", "obj": [0.45, 0.15], "tgt": [0.25, -0.15]}
    ]

    models_loaded = False
    sac_model, sac_env, sac_wenv = None, None, None
    ppo_model, ppo_env, ppo_wenv = None, None, None

    for scenario in scenarios:
        name = scenario["name"]
        formatted_name = name.replace("_", " ").title()
        print(f"\n--- Processando {formatted_name} ---")
        
        cache_file = os.path.join(data_cache_dir, f"traj_{name}.npz")
        
        if os.path.exists(cache_file):
            print(f"Lendo dados em cache de {cache_file}...")
            data = np.load(cache_file)
            sac_ee = data['sac_ee']
            sac_obj = data['sac_obj']
            target_pos = data['target_pos']
            sac_torque = data['sac_torque']
            sac_dist = float(data['sac_dist'])
            sac_actions = data['sac_actions']
            sac_yosh = data['sac_yosh']
            
            ppo_ee = data['ppo_ee']
            ppo_obj = data['ppo_obj']
            ppo_torque = data['ppo_torque']
            ppo_dist = float(data['ppo_dist'])
            ppo_actions = data['ppo_actions']
            ppo_yosh = data['ppo_yosh']
        else:
            if not models_loaded:
                print("Carregando Modelos e MuJoCo para simulação...")
                sac_path = os.path.join(base_data_path, "MujocoUR3PushEnv_sac_teste_fps_mesa_20260626_015332")
                sac_model, sac_env, sac_wenv = load_policy(sac_path, "sac")
                
                ppo_path = os.path.join(base_data_path, "MujocoUR3PushEnv_ppo_teste_fps_mesa_20260625_223152")
                ppo_model, ppo_env, ppo_wenv = load_policy(ppo_path, "ppo")
                models_loaded = True
                
            print("Rodando episódios para extração...")
            sac_ee, sac_obj, target_pos, sac_torque, sac_dist, sac_actions, sac_yosh = extract_trajectory(sac_model, sac_env, sac_wenv, scenario["obj"], scenario["tgt"])
            ppo_ee, ppo_obj, _, ppo_torque, ppo_dist, ppo_actions, ppo_yosh = extract_trajectory(ppo_model, ppo_env, ppo_wenv, scenario["obj"], scenario["tgt"])
            
            np.savez(cache_file, 
                     sac_ee=sac_ee, sac_obj=sac_obj, target_pos=target_pos, 
                     sac_torque=sac_torque, sac_dist=sac_dist, sac_actions=sac_actions, sac_yosh=sac_yosh,
                     ppo_ee=ppo_ee, ppo_obj=ppo_obj, ppo_torque=ppo_torque, 
                     ppo_dist=ppo_dist, ppo_actions=ppo_actions, ppo_yosh=ppo_yosh)
            print(f"Cache salvo em {cache_file}!")

        # --- FIGURE 1: Trajectories ---
        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6))

        # SAC Traj
        ax1.plot(sac_ee[:, 0], sac_ee[:, 1], '--', color='#4ECDC4', label='SAC End-Effector', alpha=0.7)
        ax1.plot(sac_obj[:, 0], sac_obj[:, 1], '-', color='#4ECDC4', label='SAC Objeto (Centro)', linewidth=1, alpha=0.5)

        num_steps_sac = len(sac_obj)
        for i, pos in enumerate(sac_obj):
            alpha_val = 0.01 + 0.14 * (i / max(1, num_steps_sac - 1))
            ax1.add_patch(patches.Circle(pos, radius=0.055, color='#4ECDC4', alpha=alpha_val, lw=0))

        ax1.scatter(target_pos[0], target_pos[1], color='gold', marker='*', s=400, label='Alvo', zorder=10, edgecolors='black')
        ax1.scatter(sac_obj[0, 0], sac_obj[0, 1], color='black', marker='X', s=150, label='Posição Inicial', zorder=10)

        ax1.set_xlim([0.15, 0.60])
        ax1.set_ylim([-0.30, 0.30])
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_title(f'Distância Final: {sac_dist:.4f} m', fontsize=12)
        ax1.legend(loc='upper left')
        ax1.grid(True)
        ax1.set_aspect('equal')

        # PPO Traj
        ax2.plot(ppo_ee[:, 0], ppo_ee[:, 1], '--', color='#FF6B6B', label='PPO End-Effector', alpha=0.7)
        ax2.plot(ppo_obj[:, 0], ppo_obj[:, 1], '-', color='#FF6B6B', label='PPO Objeto (Centro)', linewidth=1, alpha=0.5)

        num_steps_ppo = len(ppo_obj)
        for i, pos in enumerate(ppo_obj):
            alpha_val = 0.01 + 0.14 * (i / max(1, num_steps_ppo - 1))
            ax2.add_patch(patches.Circle(pos, radius=0.055, color='#FF6B6B', alpha=alpha_val, lw=0))

        ax2.scatter(target_pos[0], target_pos[1], color='gold', marker='*', s=400, label='Alvo', zorder=10, edgecolors='black')
        ax2.scatter(ppo_obj[0, 0], ppo_obj[0, 1], color='black', marker='X', s=150, label='Posição Inicial', zorder=10)

        ax2.set_xlim([0.15, 0.60])
        ax2.set_ylim([-0.30, 0.30])
        ax2.set_xlabel('X (m)')
        ax2.set_title(f'Distância Final: {ppo_dist:.4f} m', fontsize=12)
        ax2.legend(loc='upper left')
        ax2.grid(True)
        ax2.set_aspect('equal')

        fig1.tight_layout()
        output_img_traj = os.path.join(results_dir, f"trajectory_{name}.png")
        output_pdf_traj = os.path.join(results_dir, f"trajectory_{name}.pdf")
        fig1.savefig(output_img_traj, dpi=300, bbox_inches='tight')
        fig1.savefig(output_pdf_traj, format="pdf", bbox_inches='tight')
        plt.close(fig1)

        # --- FIGURE 2: Torque Curve ---
        fig2, ax3 = plt.subplots(figsize=(10, 6))
        ax3.plot(range(num_steps_sac), sac_torque, '-', color='#4ECDC4', label=f'SAC (Média: {np.mean(sac_torque):.2f} Nm)', linewidth=2, alpha=0.8)
        ax3.plot(range(num_steps_ppo), ppo_torque, '-', color='#FF6B6B', label=f'PPO (Média: {np.mean(ppo_torque):.2f} Nm)', linewidth=2, alpha=0.8)
        ax3.set_xlabel('Passo da Simulação')
        ax3.set_ylabel('Soma Absoluta dos Torques Articulares (Nm)')
        ax3.legend(loc='upper right')
        ax3.grid(True)

        fig2.tight_layout()
        output_img_torque = os.path.join(results_dir, f"torque_{name}.png")
        output_pdf_torque = os.path.join(results_dir, f"torque_{name}.pdf")
        fig2.savefig(output_img_torque, dpi=300, bbox_inches='tight')
        fig2.savefig(output_pdf_torque, format="pdf", bbox_inches='tight')
        plt.close(fig2)
        
        # --- FIGURE 3: Action Jitter ---
        sac_jitter = np.linalg.norm(np.diff(sac_actions, axis=0), axis=1)
        ppo_jitter = np.linalg.norm(np.diff(ppo_actions, axis=0), axis=1)

        fig3, ax4 = plt.subplots(figsize=(10, 6))

        ax4.plot(range(1, len(sac_jitter) + 1), sac_jitter, '-', color='#4ECDC4', label=f'SAC (Média: {np.mean(sac_jitter):.4f})', linewidth=2, alpha=0.8)
        ax4.plot(range(1, len(ppo_jitter) + 1), ppo_jitter, '-', color='#FF6B6B', label=f'PPO (Média: {np.mean(ppo_jitter):.4f})', linewidth=2, alpha=0.8)
        
        ax4.set_xlabel('Passo da Simulação')
        ax4.set_ylabel('Jerk (Norma da diferença da Ação)')
        ax4.legend(loc='upper right')
        ax4.grid(True)

        fig3.tight_layout()
        output_img_jitter = os.path.join(results_dir, f"action_jitter_{name}.png")
        output_pdf_jitter = os.path.join(results_dir, f"action_jitter_{name}.pdf")
        fig3.savefig(output_img_jitter, dpi=300, bbox_inches='tight')
        fig3.savefig(output_pdf_jitter, format="pdf", bbox_inches='tight')
        plt.close(fig3)

        # --- FIGURE 4: Manipulability ---
        fig4, ax5 = plt.subplots(figsize=(10, 6))

        ax5.plot(range(1, len(sac_yosh) + 1), sac_yosh, '-', color='#4ECDC4', label=f'SAC (Média: {np.mean(sac_yosh):.4f})', linewidth=2, alpha=0.8)
        ax5.plot(range(1, len(ppo_yosh) + 1), ppo_yosh, '-', color='#FF6B6B', label=f'PPO (Média: {np.mean(ppo_yosh):.4f})', linewidth=2, alpha=0.8)
        
        ax5.set_xlabel('Passo da Simulação')
        ax5.set_ylabel('Índice w (Yoshikawa)')
        ax5.legend(loc='upper right')
        ax5.grid(True)

        fig4.tight_layout()
        output_img_manip = os.path.join(results_dir, f"manipulability_{name}.png")
        output_pdf_manip = os.path.join(results_dir, f"manipulability_{name}.pdf")
        fig4.savefig(output_img_manip, dpi=300, bbox_inches='tight')
        fig4.savefig(output_pdf_manip, format="pdf", bbox_inches='tight')
        plt.close(fig4)
        
        print(f"Salvos gráficos de {name}!")

    print("Processamento concluído.")
