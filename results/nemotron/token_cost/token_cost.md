# Per-language token cost: tokens(lang) / tokens(en) on parallel MGSM questions

draft, not reviewed by a human

| tokenizer_id | revision | models | lang | pairs | mean_ratio | ci_lo | ci_hi | median_ratio | mean_tokens |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | bn | 250 | 4.194 | 4.12 | 4.269 | 4.188 | 257.8 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | de | 250 | 1.328 | 1.311 | 1.344 | 1.33 | 81.73 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | en | 250 | 1 | 1 | 1 | 1 | 61.14 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | es | 250 | 1.269 | 1.252 | 1.286 | 1.254 | 77.78 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | fr | 250 | 1.322 | 1.303 | 1.34 | 1.328 | 80.49 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | ja | 250 | 1.322 | 1.3 | 1.344 | 1.317 | 80.53 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | ru | 250 | 1.49 | 1.466 | 1.513 | 1.473 | 91.36 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | sw | 250 | 1.728 | 1.703 | 1.752 | 1.728 | 106.2 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | te | 250 | 6.254 | 6.138 | 6.369 | 6.145 | 383.9 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | th | 250 | 2.125 | 2.089 | 2.161 | 2.12 | 129.6 |
| qwen2.5 | 0661abf5f9f0ee338970d091052a26c8efa51974 | Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct | zh | 250 | 1.082 | 1.063 | 1.102 | 1.074 | 65.65 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | bn | 250 | 1.877 | 1.848 | 1.906 | 1.853 | 116.8 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | de | 250 | 1.176 | 1.162 | 1.19 | 1.182 | 73.36 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | en | 250 | 1 | 1 | 1 | 1 | 62.18 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | es | 250 | 1.158 | 1.141 | 1.174 | 1.14 | 72 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | fr | 250 | 1.161 | 1.145 | 1.176 | 1.154 | 71.73 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | ja | 250 | 1.406 | 1.382 | 1.43 | 1.418 | 86.99 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | ru | 250 | 1.337 | 1.319 | 1.357 | 1.325 | 83.2 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | sw | 250 | 1.602 | 1.578 | 1.625 | 1.59 | 100 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | te | 250 | 2.074 | 2.042 | 2.107 | 2.057 | 129.1 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | th | 250 | 1.97 | 1.938 | 2.001 | 1.967 | 122.5 |
| nemotron | 0d51902da1f8869f83413ce642fab402fa5641e0 | Nemotron-Labs Diffusion 3B | zh | 250 | 1.373 | 1.349 | 1.397 | 1.364 | 85.22 |
