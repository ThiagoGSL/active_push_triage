Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " GERANDO VÍDEO DE AVALIAÇÃO - PPO (TESTE FPS MESA) " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

python -m ur3_push_rl_sb3.evaluate_warp_video --evalPath ur3_push_data\rl\MujocoUR3PushEnv_ppo_teste_fps_mesa_20260625_223152 --eVideoName video_ppo_teste_fps_mesa_v2 --eNumEvalEpisodes 5

if ($LASTEXITCODE -ne 0) {
    Write-Host "Erro ao gerar vídeo do PPO." -ForegroundColor Red
}

Write-Host "`n==========================================================" -ForegroundColor Yellow
Write-Host " GERANDO VÍDEO DE AVALIAÇÃO - SAC (TESTE FPS MESA) " -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Yellow

python -m ur3_push_rl_sb3.evaluate_warp_video --evalPath ur3_push_data\rl\MujocoUR3PushEnv_sac_teste_fps_mesa_20260626_015332 --eVideoName video_sac_teste_fps_mesa_v2 --eNumEvalEpisodes 5

if ($LASTEXITCODE -ne 0) {
    Write-Host "Erro ao gerar vídeo do SAC." -ForegroundColor Red
}

Write-Host "`n==========================================================" -ForegroundColor Green
Write-Host " VÍDEOS GERADOS COM SUCESSO!                              " -ForegroundColor Green
Write-Host " Os arquivos .mp4 estão na pasta ur3_push_data\rl\videos  " -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
