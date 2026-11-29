# round-3 screen: name|cfg (r3_dev.py), 32 episodes each (val idx 100-131, seed 0) vs results/r2_ctrl.jsonl
C_home|{"escape": "home", "trace": true}
D_guard|{"guard_skip": 2, "trace": true}
x8_exec2_n32|{"n_execute": 2, "n_candidates": 32}
x15_cem|{"noise_iters": 2}
x21_boost|{"boost": 48, "trace": true}
C_raise|{"escape": "raise", "trace": true}
x35_mix|{"noise_scales": [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}
x24_anti|{"noise_scheme": "antithetic"}
x13_medoid|{"select": "medoid"}
x17_zscore|{"metric": "zscore"}
x18_wp2|{"wm_context": 2}
x29_reach|{"reach_cost": 1.0}
x56_hand|{"hand_proj": 3, "hand_alpha": 0.5}
x27_inv|{"inv_penalty": 0.5}
x68_persist|{"noise_scheme": "persist"}
x57_anchor|{"anchor": 0.5}
x26_euler5_n32|{"euler_steps": 5, "n_candidates": 32}
x45_servo|{"servo": 2}
x23_pyramid|{"pyramid_lag": 1}
