# UR3 Object Pushing - Reinforcement Learning

Este repositório contém o ambiente e os scripts de treinamento de **Aprendizado por Reforço Profundo (Deep RL)** para a tarefa de empurrar objetos utilizando o manipulador robótico **Universal Robots UR3**.

Todo o projeto foi construído sobre o simulador [MuJoCo](https://mujoco.org/) acelerado em GPU utilizando a tecnologia **MuJoCo Warp**, permitindo a simulação massivamente paralela de milhares de instâncias simultâneas do robô.

<p align="center">
  <img src="assets/pushing_task_1.jpeg" width="19%">
  <img src="assets/pushing_task_2.jpeg" width="19%">
  <img src="assets/pushing_task_3.jpeg" width="19%">
  <img src="assets/pushing_task_4.jpeg" width="19%">
  <img src="assets/pushing_task_5.jpeg" width="19%">
</p>
---

## Configuração do Ambiente

Para rodar este projeto, é necessário instalar as dependências em um ambiente virtual Python (recomenda-se Python 3.10+):

```bash
# 1. Crie o ambiente virtual
python -m venv .venv

# 2. Ative o ambiente
# No Windows:
.\.venv\Scripts\activate
# No Linux/Mac:
source .venv/bin/activate

# 3. Instale o repositório em modo editável com as dependências
pip install -e .
```

*Dica: Se planeja treinar novos modelos utilizando a GPU em massa, certifique-se de ter os drivers da NVIDIA atualizados para o suporte ao `mujoco-warp` e CUDA 12.*

---

## Estrutura do Repositório

O projeto foi organizado de forma modular para facilitar a reproducibilidade e a escalabilidade dos experimentos:

* **`ur3_push_mujoco/`**: Estrutura principal do projeto. Contém o simulador base, os controladores cinemáticos do UR3 (`mujoco_utils.py`), os arquivos `.xml` dos robôs/cenas (na pasta `assets/`) e os wrappers Gym para treinamento e teste.
* **`ur3_push_rl_sb3/`**: Scripts principais de modelagem de RL, conectando os ambientes ao *Stable Baselines 3*.
* **`pretrained_models/`**: Diretório principal para armazenar os pesos das redes neurais finais (ex: `best_model.zip`) que você deseja manter rastreados no Git para avaliação.
* **`evaluations_suite/`**: Conjunto de scripts isolados para geração de métricas pós-treino (trajetórias, heatmaps, matrizes de sucesso, curvas de recompensa). Eles leem os modelos de `pretrained_models/` e cospem os gráficos em `evaluations_suite/results/`.
* **`scripts/`**: Ponto de entrada fácil. Contém utilitários em PowerShell (`.ps1`) para você acionar os treinamentos com o hiperparâmetros pré-aprovados.
* **`ur3_push_data/`**: *(Ignorada pelo Git)* Pasta gerada automaticamente durante os novos treinamentos para armazenar os checkpoints, checkpoints intermediários e logs do TensorBoard de forma segura na sua máquina local sem poluir a nuvem.

---

## Como Treinar Novos Modelos

### Treinamento Rápido (Com Parâmetros Pré-Aprovados)
Se você quer reproduzir os agentes do artigo diretamente com os hiperparâmetros consolidados, não precisa configurar nada. Basta invocar o script raiz:

```powershell
.\scripts\train_models.ps1
```
O script disparará os algoritmos (PPO ou SAC) configurados e todo o resultado bruto do treinamento (incluindo Tensorboard) será despejado na sua pasta local `ur3_push_data/rl/`.

### Treinamento Customizado (Direto no Python)
Se você quer experimentar com a arquitetura ou modificar a simulação, pode iniciar um agente através do script Python principal de treinamento.

```bash
python -m ur3_push_rl_sb3.train --algorithm ppo --useWarp 1 --numTrain 1024 --totalLearningTimesteps 10000000
```
Por exemplo, para treinar um agente alterando o *success bonus* e o fator de escala de ação:
```bash
python -m ur3_push_rl_sb3.train --algorithm sac --successBonus 10.0 --actionScalingFactor 0.05
```

Há dezenas de parâmetros de ambiente e treinamento configuráveis. Para visualizar a lista completa de opções e hiperparâmetros suportados:
```bash
python -m ur3_push_rl_sb3.train --help
```
*Observação: Os arquivos de avaliação, logs e checkpoints automáticos (`best_model.zip`) serão salvos automaticamente no diretório local `ur3_push_data/rl/RUN_NAME`, onde `RUN_NAME` é dinamicamente gerado a partir dos parâmetros e data.*

---

## Como Avaliar e Gerar Gráficos

Se o seu treinamento gerou uma política promissora, o fluxo de avaliação é direto:

1. **Promova o Modelo**: Copie a pasta do experimento (ex: `MujocoUR3PushEnv_ppo_novo`) de `ur3_push_data/rl/` e coloque dentro de `pretrained_models/`.
2. **Atualize os Caminhos**: Abra os scripts desejados dentro de `evaluations_suite/` e certifique-se de que a variável `ppo_path` ou `sac_path` aponte para o nome exato da sua nova pasta em `pretrained_models`.
3. **Gere os Gráficos**: Rode qualquer script da suíte. Exemplo:
   ```bash
   python evaluations_suite/plot_steps_to_success.py
   ```
4. **Gere Vídeos (Renderização)**: Utilize o comando oficial de renderização informando o caminho:
   ```bash
   python -m ur3_push_rl_sb3.evaluate_warp_video --evalPath pretrained_models\NOME_DA_PASTA --eVideoName video_final --eNumEvalEpisodes 5
   ```
   *(Ou execute `.\scripts\evaluate_models.ps1` caso queira renderizar os modelos clássicos do artigo).*

5. **Colete os Resultados**: Os scripts dinamicamente acharão os caminhos e exportarão PDFs, PNGs e `.mp4` em altíssima qualidade diretamente nas pastas de `results` e `videos`!

---

## Agradecimentos (Acknowledgements)

Este projeto foi construído e expandido a partir da infraestrutura base disponível no repositório [precise_pushing](https://github.com/ubi-coro/precise_pushing/tree/main). Gostaria de agradecer aos autores originais por suas contribuições ao código aberto e à comunidade de pesquisa.
