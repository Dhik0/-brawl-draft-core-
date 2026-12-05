cargo build --release
$exePath = ".\target\release\brawl-draft-core.exe"
$round = 0

Write-Host "=== 启动不间断抓取守护进程 (按 Ctrl+C 停止) ===" -ForegroundColor Green

while ($true) {
    $round++
    $now = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$now] 第 $round 轮抓取启动..." -ForegroundColor Cyan

    # 热玩家：高段位、刷新窗口短，battle_hash 去重保证重复抓不会重复入库
    & $exePath crawl --limit 2000 --hot --hot-tier 19 --hot-refresh-minutes 60

    $hotCode = $LASTEXITCODE
    $now = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$now] 第 $round 轮：常规抓取 (退出码: $hotCode)..." -ForegroundColor Cyan

    & $exePath crawl --limit 4000

    $code = $LASTEXITCODE
    $end = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$end] 第 $round 轮结束 (退出码: $code)，立即开始下一轮..." -ForegroundColor Yellow
}
