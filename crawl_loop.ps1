# 不间断抓取守护进程（按 Ctrl+C 停止）
#
# 队列调度已经下沉到 players.next_due_at：高段位玩家 1h 回访、沉默玩家成倍退避，
# 所以不再需要「热玩家轮 / 常规轮」交替，一个命令循环跑就行。
# 退出码 2 表示「本轮没有到期玩家」，睡一会儿再看，避免进程空转。
$exePath = ".\target\release\brawl-draft-core.exe"
$round = 0

cargo build --release
Write-Host "=== 启动不间断抓取守护进程 (按 Ctrl+C 停止) ===" -ForegroundColor Green

while ($true) {
    $round++
    $now = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$now] 第 $round 轮抓取启动..." -ForegroundColor Cyan

    & $exePath crawl --limit 4000
    $code = $LASTEXITCODE

    $end = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    if ($code -eq 2) {
        Write-Host "[$end] 第 $round 轮：无到期玩家，30s 后重试..." -ForegroundColor Yellow
        Start-Sleep -Seconds 30
    } else {
        Write-Host "[$end] 第 $round 轮结束 (退出码: $code)，立即开始下一轮..." -ForegroundColor Yellow
    }
}
