#!/usr/bin/env python
import os, sys, json, pickle, shutil
import numpy as np
import torch

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, EvalCallback, StopTrainingOnMaxEpisodes
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from ur3_push_rl_sb3.make_envs import make_vec_envs, make_warp_env
from ur3_push_rl_sb3.utils import (parse_args, 
                                     get_run_name, 
                                     get_log_paths, 
                                     close_envs, 
                                     get_system_info_dict, 
                                     linear_lr_schedule)
from ur3_push_rl_sb3.custom_callbacks import CustomCheckpointCallback
from stable_baselines3.common.torch_layers import CombinedExtractor
from ur3_push_rl_sb3.custom_features_extractors import GRUExtractor

def _load_model_by_algorithm(algorithm: str, path: str, env):
    """Loads a PPO or SAC model from a checkpoint, auto-detecting algorithm."""
    algo = algorithm.lower() if algorithm else "ppo"
    if algo == "sac":
        return SAC.load(path=path, env=env)
    return PPO.load(path=path, env=env)

def main():
    config, cmd_args, config_parser = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # log paths
    eval_dir_name = "evaluation"
    log_dir_name = "logs"
    cp_dir_name = "checkpoint"

    if config.resumePath is not None:
        # ── Resume mode ──────────────────────────────────────────────────────
        # Derive all paths from the existing run directory supplied by the user.
        save_path = os.path.normpath(config.resumePath)
        eval_path = os.path.join(save_path, eval_dir_name)
        log_path  = os.path.join(save_path, log_dir_name)
        cp_path   = os.path.join(save_path, cp_dir_name)

        if not os.path.isdir(save_path):
            print(f"[ERROR] --resumePath directory does not exist: {save_path}")
            sys.exit(1)
        if not os.path.isdir(cp_path):
            print(f"[ERROR] No checkpoint found inside: {cp_path}\n"
                  f"        Start a new run first so that a checkpoint is created.")
            sys.exit(1)

        print(f"\n[Resume] Continuing training from: {save_path}")
        continue_train = "y"
        reset_num_timesteps = False
        override_monitor_logs = False

        # Restore logs/evaluation from the checkpoint snapshot
        shutil.rmtree(path=log_path, ignore_errors=True)
        shutil.rmtree(path=eval_path, ignore_errors=True)
        shutil.copytree(src=os.path.join(cp_path, log_dir_name), dst=log_path)
        shutil.copytree(src=os.path.join(cp_path, eval_dir_name), dst=eval_path)

        # Load RNG states saved at checkpoint
        with open(os.path.join(cp_path, "rng_states_gymenvs.pkl"), mode="rb") as rng_env_file:
            rng_states_envs = pickle.load(rng_env_file)

    else:
        # ── New run mode ──────────────────────────────────────────────────────
        save_path, eval_path, log_path, cp_path = get_log_paths(
            config.logDir,
            get_run_name(config, cmd_args, config_parser),
            eval_dir_name,
            log_dir_name,
            cp_dir_name,
        )

        continue_train = ""
        reset_num_timesteps = True
        rng_states_envs = None
        override_monitor_logs = True

        # A timestamp-based name is always unique, so log_path should never exist.
        # Guard kept for safety (e.g. two processes started within the same second).
        if os.path.exists(log_path):
            print(f"\n[WARNING] log path already exists: {save_path}")
            while continue_train not in ["y", "n", "r"]:
                continue_train = input("Continue training (y), Restart and overwrite (r), or Cancel (n)? ")

            if continue_train == "n":
                print("No files have been changed.")
                sys.exit()
            elif continue_train == "r":
                print(f"Overwriting existing log path: {save_path}")
                shutil.rmtree(save_path)
                os.makedirs(save_path, exist_ok=True)
            elif not os.path.exists(cp_path):
                print("Cannot continue training: log path exists, but no checkpoint found\n")
                sys.exit()
            else:
                reset_num_timesteps = False
                override_monitor_logs = False
                shutil.rmtree(path=log_path)
                shutil.rmtree(path=eval_path)
                shutil.copytree(src=os.path.join(cp_path, log_dir_name), dst=log_path)
                shutil.copytree(src=os.path.join(cp_path, eval_dir_name), dst=eval_path)
                with open(os.path.join(cp_path, "rng_states_gymenvs.pkl"), mode="rb") as rng_env_file:
                    rng_states_envs = pickle.load(rng_env_file)

    
    try:
        # object reset options
        object_reset_options = { 
                                "obj_type": config.objType,
                                "obj_mass": config.objMass,
                                "obj_sliding_friction": config.objSlidingFriction,
                                "obj_torsional_friction": config.objTorsionalFriction,
                                "obj_size_0": config.objSize0,
                                "obj_size_1": config.objSize1,
                                "obj_size_2": config.objSize2,
                                "obj_xy_pos": np.array(config.objXYPos, dtype=np.float64) if config.objXYPos is not None else None,
                                "obj_quat": np.array(config.objQuat, dtype=np.float64) if config.objQuat is not None else None,
                                "target_xy_pos": np.array(config.targetXYPos, dtype=np.float64) if config.targetXYPos is not None else None,
                                "target_quat": np.array(config.targetQuat, dtype=np.float64) if config.targetQuat is not None else None,            
                                }
        
        # env_kwargs
        env_kwargs = {
                "object_reset_options": object_reset_options,
                "fixed_object_height": config.fixedObjectHeight,
                "sample_mass_slidfric_from_uniform_dist": config.sampleMassFricFromUniformDist,
                "scale_exponential": config.scaleExponential,
                "threshold_pos": config.thresholdPos,
                "sparse_reward": config.sparseReward,
                "n_substeps": config.numSimSteps,
                "action_scaling_factor": config.actionScalingFactor
            }
        if "Simple" not in config.envStr:
            env_kwargs.update({
                "fixed_object_height_VAE": config.fixedObjectHeight,
                "threshold_zangle": config.thresholdzAngle,
                "threshold_latent_space": config.thresholdLatentSpace,
                "ground_truth_dense_reward": config.groundTruthDenseReward,
                "consider_object_orientation": config.considerObjectOrientation,
                "latent_dim": config.latentDim,
                "encode_ee_pos": config.encodeEEPos,
                "use_fingertip_sensor": config.useFingertipSensor,
                "use_obs_history": config.useGRUFeatExtractor,
                "num_stack_obs": config.numStackedObs
            })
        else:
            # SimpleEnv-specific params
            env_kwargs.update({
                "ee_to_obj_reward_scale":      config.eeToObjRewardScale,
                "torque_penalty_scale":        config.torquePenaltyScale,
                "manipulability_reward_scale": config.manipulabilityRewardScale,
                "manipulability_metric":       config.manipulabilityMetric,
                "action_rate_penalty_scale":   config.actionRatePenaltyScale,
                "success_bonus":               config.successBonus,
                "early_termination_on_success": bool(config.earlyTerminationOnSuccess),
                "randomize_initial_joints":    bool(config.randomizeInitialJoints),
                "use_null_space_control":      bool(getattr(config, 'useNullSpaceControl', 1)),
            })
    
        env_kwargs.update({"render_mode": "rgb_array",
                            "use_sim_config": config.useSimConfig,
                            "safety_dq_scale": config.safetyDQScale}) 
        vec_env_cls = SubprocVecEnv if config.numTrain > 1 else DummyVecEnv
        env_has_id = False
    
        # make envs
        if getattr(config, 'useWarp', 0):
            # --- MuJoCo Warp: GPU batch (N mundos em paralelo) ---
            print(f"[WarpVecEnv] Usando MuJoCo Warp com nworld={config.numTrain} mundos na GPU")
            train_envs, eval_env = make_warp_env(
                num_train=config.numTrain,
                num_eval=config.nEvalEpisodes,
                max_episode_steps=config.maxEpisodeSteps,
                sparse_reward=bool(config.sparseReward),
                ee_to_obj_reward_scale=config.eeToObjRewardScale,
                action_scaling_factor=config.actionScalingFactor,
                n_substeps=config.numSimSteps,
                seed=config.trainSeed,
                torque_penalty_scale=config.torquePenaltyScale,
                manipulability_reward_scale=config.manipulabilityRewardScale,
                manipulability_metric=config.manipulabilityMetric,
                action_rate_penalty_scale=config.actionRatePenaltyScale,
                success_bonus=config.successBonus,
                early_termination_on_success=bool(config.earlyTerminationOnSuccess),
                randomize_initial_joints=bool(config.randomizeInitialJoints),
                use_null_space_control=bool(getattr(config, 'useNullSpaceControl', 1)),
                threshold_pos=config.thresholdPos,
            )
            
            if getattr(config, 'numStackedObs', None) is not None:
                from stable_baselines3.common.vec_env import VecFrameStack
                print(f"[WarpVecEnv] Aplicando Frame Stacking (n={config.numStackedObs})")
                train_envs = VecFrameStack(train_envs, n_stack=config.numStackedObs)
                eval_env = VecFrameStack(eval_env, n_stack=config.numStackedObs)

            # --- VEC MONITOR (Adicionado) ---
            from stable_baselines3.common.vec_env import VecMonitor
            print(f"[WarpVecEnv] Aplicando VecMonitor")
            train_envs = VecMonitor(train_envs, os.path.join(log_path, "train_warp"))
            if eval_env is not None:
                eval_env = VecMonitor(eval_env, os.path.join(log_path, "eval_warp"))

            if getattr(config, 'useWarp', 0) and getattr(config, 'normalizeReward', True):
                # VecNormalize: normaliza apenas o reward (obs ja sao bem-condicionadas)
                # eval_env: norm_reward=False para que as metricas de avaliacao sejam legíveis
                vecnorm_path = os.path.join(cp_path, 'vecnormalize.pkl') if continue_train not in ['', 'r'] else None
                if vecnorm_path and os.path.exists(vecnorm_path):
                    print(f"[VecNormalize] Restaurando estatisticas de: {vecnorm_path}")
                    train_envs = VecNormalize.load(vecnorm_path, train_envs)
                    train_envs.training = True
                    train_envs.norm_reward = True
                else:
                    print("[VecNormalize] Inicializando normalizacao de reward (norm_obs=False, norm_reward=True)")
                    train_envs = VecNormalize(train_envs, norm_obs=False, norm_reward=True, clip_reward=10.0)
                # Eval env: compartilha stats de obs mas NAO normaliza reward (para avaliacao legivel)
                eval_env = VecNormalize(eval_env, norm_obs=False, norm_reward=False, training=False)
        else:
            # --- CPU: SubprocVecEnv (comportamento original) ---
            train_envs, eval_env = make_vec_envs(config.envStr, 
                                                env_has_id,
                                                log_path, 
                                                vec_env_cls,
                                                config.numTrain, 
                                                config.trainSeed, 
                                                config.evalSeed, 
                                                rng_states_envs,
                                                override_monitor_logs,
                                                max_episode_steps=config.maxEpisodeSteps,
                                                **env_kwargs)
    
    
        if continue_train in ["", "r"]: # train new model
            # garante que o diretório de logs existe (WarpVecEnv não cria via Monitor)
            os.makedirs(log_path, exist_ok=True)
            # save config
            with open(os.path.join(log_path,"config.txt"),"w") as f:
                json.dump(config.__dict__, f, indent=2)
            
            # save system info
            system_info_dict = get_system_info_dict()
            with open(os.path.join(log_path, "system_info.txt"), "w") as f:
                json.dump(system_info_dict, f, indent=2)
    
            # policy
            policy_kwargs = dict(
                                share_features_extractor=config.shareFeatExtractor,
                                net_arch=config.policyNetArch)
    
            if config.useGRUFeatExtractor:
                policy_kwargs.update(dict(
                                features_extractor_class = GRUExtractor,
                                features_extractor_kwargs = {"features_dim": config.GRUFeaturesDim}
                ))
            else:
                policy_kwargs.update(dict(features_extractor_class = CombinedExtractor))
    
            # learning rate
            if config.useLinearlrSchedule:
                lr = linear_lr_schedule(initial_value=config.ppolr)
            else:
                lr = config.ppolr
    
            # Algorithm selection
            algorithm = getattr(config, 'algorithm', 'ppo').lower()
            if algorithm == "sac":
                # SAC: off-policy, usa replay buffer
                # policy_kwargs para SAC nao suporta share_features_extractor
                sac_policy_kwargs = dict(net_arch=config.policyNetArch)
                if config.useGRUFeatExtractor:
                    sac_policy_kwargs.update(dict(
                        features_extractor_class=GRUExtractor,
                        features_extractor_kwargs={"features_dim": config.GRUFeaturesDim}
                    ))
                model = SAC(
                    policy="MultiInputPolicy",
                    env=train_envs,
                    learning_rate=config.sacLr,
                    buffer_size=config.sacBufferSize,
                    batch_size=config.sacBatchSize,
                    tau=config.sacTau,
                    gamma=config.sacGamma,
                    learning_starts=config.sacLearningStarts,
                    train_freq=config.sacTrainFreq,
                    gradient_steps=config.sacGradientSteps,
                    ent_coef=config.sacEntCoef,
                    policy_kwargs=sac_policy_kwargs,
                    tensorboard_log=log_path,
                    verbose=1,
                    seed=config.trainSeed,
                    device=device
                )
                print(f"[Algorithm] SAC | lr={config.sacLr} | buffer={config.sacBufferSize}")
            else:
                # PPO: on-policy (comportamento original)
                model = PPO(
                    policy = "MultiInputPolicy",
                    env = train_envs,
                    learning_rate = lr,
                    n_steps = config.nSteps,
                    batch_size = config.batchSize,
                    n_epochs = config.nEpochs,
                    gamma = config.gamma,
                    clip_range = config.clipRange,
                    ent_coef = config.entCoef,
                    tensorboard_log=log_path,
                    policy_kwargs = policy_kwargs,
                    verbose=1,
                    seed=config.trainSeed,
                    device=device
                )
                print(f"[Algorithm] PPO | lr={lr if isinstance(lr, float) else 'linear_schedule'} | n_steps={config.nSteps}")
    
        else:
            # continue_train == "y": resume from checkpoint
            # Detect algorithm from saved config to ensure correct class is used
            _cfg_path = os.path.join(cp_path, "..", "logs", "config.txt")
            _saved_algo = "ppo"
            if os.path.exists(_cfg_path):
                with open(_cfg_path) as _f:
                    _saved_algo = json.load(_f).get("algorithm", "ppo")
            model = _load_model_by_algorithm(_saved_algo, path=os.path.join(cp_path, "model"), env=train_envs)
            print(f"[Resume] Loaded {_saved_algo.upper()} checkpoint from: {cp_path}")
            # Restaurar VecNormalize se existir (ja carregado acima, mas garante sync)
            vecnorm_path = os.path.join(cp_path, 'vecnormalize.pkl')
            if isinstance(train_envs, VecNormalize) and os.path.exists(vecnorm_path):
                train_envs.load(vecnorm_path, train_envs)
    
        # logger
        logger = configure(log_path, ["stdout", "csv", "tensorboard"])
        model.set_logger(logger)
    
        # callbacks
        stop_train_cb = StopTrainingOnMaxEpisodes(max_episodes=config.maxTrainEpisodes, verbose=1)
        # Para Warp, evalFreq ja foi calculado com base em numTrain no utils.py,
        # e o EvalCallback conta em gym steps (cada step = 1 no WarpVecEnv, mas envolve N mundos).
        # Nao dividir novamente por numTrain para evitar avaliacao a cada step.
        if getattr(config, 'useWarp', 0):
            eval_freq_steps = max(1, config.evalFreq)  # ja em gym steps
        else:
            eval_freq_steps = max(1, int(config.evalFreq / config.numTrain))
        eval_cb = EvalCallback( eval_env, 
                                best_model_save_path=eval_path,
                                log_path=eval_path, 
                                eval_freq=eval_freq_steps,
                                n_eval_episodes=config.nEvalEpisodes,
                                deterministic=config.determinsticEvalPolicy)
        checkpoint_cb = CustomCheckpointCallback(
                                calls_before_saving=1, # save after the first eligible rollout (evalFreq was wrong unit: steps vs rollouts)
                                save_freq=config.saveFreq,
                                save_path=save_path,
                                cp_path=cp_path,
                                train_envs=train_envs,
                                eval_env=eval_env,
                                log_dir_name=log_dir_name,
                                eval_dir_name=eval_dir_name,
                                verbose=2)
        callbacks = CallbackList([eval_cb, checkpoint_cb, stop_train_cb])
            
        # train model
        model.learn(total_timesteps=config.totalLearningTimesteps - model.num_timesteps,
                    callback=callbacks,
                    log_interval=1,
                    reset_num_timesteps=reset_num_timesteps,
                    progress_bar=True)
        
    except KeyboardInterrupt:
        pass
    except Exception:
        close_envs(train_envs, eval_env, config)
        raise
    else:
        close_envs(train_envs, eval_env, config)

if __name__ == '__main__':
    main()
