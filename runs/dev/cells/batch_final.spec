# run-name             agent         settings (cell 8's candidates=16, generate=16, execute=1, tau=0.25 pass through)
idea-bf16-sampler      agent_v5.py   {"sample_dtype": "bf16"}
idea02-pursuit-final   agent_v2.py   {"sample_dtype": "bf16", "target": "pursuit", "cost": "final"}
idea02-pursuit-path    agent_v2.py   {"sample_dtype": "bf16", "target": "pursuit", "cost": "path"}
idea05-tau05-path      agent_v5.py   {"sample_dtype": "bf16", "tau_set": 0.5, "cost": "path"}
idea07-tau05-warm      agent_v5.py   {"sample_dtype": "bf16", "tau_set": 0.5, "warm": true, "guard": 0.1}
idea07-warm            agent_v5.py   {"sample_dtype": "bf16", "warm": true, "guard": 0.1}
idea03-stall-release   agent_v5.py   {"sample_dtype": "bf16", "stall_rho": 1.3, "stall_k": 24}
idea13-abstain         agent_v5.py   {"sample_dtype": "bf16", "abstain_rho": 1.5, "abstain_k": 24}
idea14-mc-dropout4     agent_v5.py   {"sample_dtype": "bf16", "mc": 4}
idea06-64-candidates   agent_v5.py   {"sample_dtype": "bf16", "n_cand": 64}
