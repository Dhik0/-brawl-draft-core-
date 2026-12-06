//! SQLite 存储层：建表、玩家队列调度、对局清洗与哈希去重入库。
//!
//! 去重是整条链路的核心：同一场 3v3 对局会被 6 名玩家的 battlelog 各抓到一次，
//! 因此 `battle_hash = SHA256(battle_time | 排序后的 6 个 tag)` 必须与玩家顺序无关。

use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDateTime, Utc};
use rusqlite::{params, Connection, Row};
use sha2::{Digest, Sha256};
use tracing::{debug, warn};

use crate::config::Config;
use crate::models::api::BattleItem;

/// 建表语句。`brawlers` 是辅助字典表：`battles` 里只存整数 ID，
/// 导出时靠它把 ID 还原成名字。
const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS players (
    tag             TEXT PRIMARY KEY,
    tier            INTEGER NOT NULL DEFAULT 0,
    last_crawled_at INTEGER NOT NULL DEFAULT 0,
    next_due_at     INTEGER NOT NULL DEFAULT 0,
    miss            INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS battles (
    battle_hash TEXT PRIMARY KEY,
    battle_time TEXT NOT NULL,
    mode        TEXT NOT NULL,
    map_name    TEXT NOT NULL,
    avg_tier    INTEGER NOT NULL,
    winners_json TEXT NOT NULL,
    losers_json  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS brawlers (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

-- 地图字典：维护去重后的地图集合，stats 里数它就行（26 行），
-- 不必每轮对 1000 万行的 battles 做 COUNT(DISTINCT)。
CREATE TABLE IF NOT EXISTS battle_maps (
    map_name TEXT PRIMARY KEY
);

-- 404 过的 tag 存档：API 只回 404，不区分「删号 / 永久封 / 临时封」，
-- 把最后已知段位留下来，才能事后看分布（高段位扎堆 → 更像封号）。
-- 只是观测表，不参与调度；玩家本身仍留在 players 里按退避回访。
CREATE TABLE IF NOT EXISTS dead_tags (
    tag           TEXT PRIMARY KEY,
    last_tier     INTEGER NOT NULL DEFAULT 0,
    first_seen_at INTEGER NOT NULL,
    last_seen_at  INTEGER NOT NULL,
    hits          INTEGER NOT NULL DEFAULT 1
);

-- 单行计数器：battles 总量由触发器精确维护，避免每轮全表 COUNT。
CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v INTEGER NOT NULL
);

CREATE TRIGGER IF NOT EXISTS trg_battles_after_insert AFTER INSERT ON battles
BEGIN
    UPDATE meta SET v = v + 1 WHERE k = 'battles';
    INSERT OR IGNORE INTO battle_maps (map_name) VALUES (NEW.map_name);
END;

CREATE INDEX IF NOT EXISTS idx_players_last_crawled ON players (last_crawled_at);
CREATE INDEX IF NOT EXISTS idx_battles_map ON battles (map_name);
"#;

/// 入库过滤参数。
#[derive(Debug, Clone, Copy)]
pub struct IngestFilter {
    /// 对局 6 人平均段位下限（1~22，16 = 传奇 I）。
    pub min_tier: i64,
    /// 雪球扩充时新玩家的入队门槛（1~22，15 = 神话 III）。
    /// 低于该段位的玩家不会被加入抓取队列，避免队列被低分段稀释。
    pub min_enqueue_tier: i64,
    pub season_start: DateTime<Utc>,
}

impl From<&Config> for IngestFilter {
    fn from(cfg: &Config) -> Self {
        Self {
            min_tier: cfg.min_tier,
            min_enqueue_tier: cfg.min_enqueue_tier,
            season_start: cfg.season_start,
        }
    }
}

/// 一条已清洗完成、可直接落库的对局。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BattleRow {
    pub battle_hash: String,
    pub battle_time: String,
    pub mode: String,
    pub map_name: String,
    pub avg_tier: i64,
    pub winners: Vec<i64>,
    pub losers: Vec<i64>,
}

/// 被丢弃的对局原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterReason {
    /// 非 3v3 排位赛（友谊赛、人机、吃鸡等）
    NotRanked,
    /// 平局
    Draw,
    /// 早于赛季重置时间
    BeforeSeason,
    /// 平均段位低于阈值
    BelowTier,
    /// 字段缺失或结构异常
    Malformed(&'static str),
}

impl FilterReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FilterReason::NotRanked => "not_ranked",
            FilterReason::Draw => "draw",
            FilterReason::BeforeSeason => "before_season",
            FilterReason::BelowTier => "below_tier",
            FilterReason::Malformed(why) => why,
        }
    }
}

/// 单条对局的入库结果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestOutcome {
    /// 新对局已写入，附带本局出现的 6 名玩家 Tag（用于滚雪球扩充）
    Inserted(Vec<String>),
    /// 哈希已存在，跳过
    Duplicate,
    /// 未通过清洗规则
    Filtered(FilterReason),
}

/// 已抓取玩家的默认刷新间隔：6 小时。
///
/// 队列里的玩家被抓过之后不会立刻回到队头，必须等这个窗口过去才会重新排队。
/// 没有这个窗口时，只要「玩家总数 < 单轮 limit」，每轮都会重扫同一批人，
/// 重复率会接近 100%。
pub const DEFAULT_CRAWL_REFRESH_SECS: i64 = 6 * 3600;
/// 高段位玩家的默认刷新间隔：1 小时。
pub const DEFAULT_HOT_REFRESH_SECS: i64 = 3600;
/// 高段位门槛，默认 19（大师 I）。
pub const DEFAULT_HOT_TIER: i64 = 19;
/// 连续无产出时刷新间隔的退避上限（倍数）。8 表示最慢 9×基准间隔：
/// 6h 基准最慢约 54h 回访一次，仍能召回掉段/回坑的玩家。
pub const DEFAULT_MAX_MISS: i64 = 8;

/// 每个玩家的调度参数。
///
/// 刷新窗口不再是「本轮进程的全局变量」，而是写进 `players.next_due_at`：
/// 高段位玩家按 `hot_secs` 回访，其余按 `base_secs`，连续无产出再成倍退避。
#[derive(Debug, Clone, Copy)]
pub struct Schedule {
    /// 常规玩家的刷新间隔（秒）。
    pub base_secs: i64,
    /// 段位 >= `hot_tier` 的玩家刷新间隔（秒）。
    pub hot_secs: i64,
    /// 高段位门槛（1~22）。
    pub hot_tier: i64,
    /// 连续无产出/404 的退避倍数上限。
    pub max_miss: i64,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            base_secs: DEFAULT_CRAWL_REFRESH_SECS,
            hot_secs: DEFAULT_HOT_REFRESH_SECS,
            hot_tier: DEFAULT_HOT_TIER,
            max_miss: DEFAULT_MAX_MISS,
        }
    }
}

/// 数据库统计信息。
#[derive(Debug, Clone, Copy, Default)]
pub struct DbStats {
    pub players: i64,
    /// 从未成功抓取过（`last_crawled_at = 0`）的玩家数。
    pub pending_players: i64,
    /// 本轮真正可抓取的数量：`next_due_at <= now`。
    pub due_players: i64,
    pub battles: i64,
    pub maps: i64,
    /// 累计 404 过的 tag 数（观测用，见 `dead_tags` 表）。
    pub dead_tags: i64,
}

/// SQLite 连接封装。
pub struct Db {
    conn: Connection,
    /// 调度参数，见 [`Schedule`]。
    schedule: Schedule,
    /// 是否处于显式批量事务中（内部方法据此避免嵌套 BEGIN）。
    in_batch: bool,
    /// 刚 ALTER 出 `next_due_at` 列，还需要按真实窗口回填一次。
    needs_due_backfill: bool,
}

impl Db {
    /// 打开（并按需创建）数据库文件。
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("创建数据库目录 {} 失败", parent.display()))?;
            }
        }
        let conn = Connection::open(path)
            .with_context(|| format!("打开数据库 {} 失败", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;",
        )
        .context("设置 SQLite PRAGMA 失败")?;
        Self::init(conn)
    }

    /// 内存数据库，供测试与 dry-run 使用。
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("创建内存数据库失败")?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.busy_timeout(Duration::from_secs(5))
            .context("设置 busy_timeout 失败")?;
        conn.execute_batch(SCHEMA).context("初始化表结构失败")?;
        // 老库升级：CREATE TABLE IF NOT EXISTS 不会补列，只能 ALTER。
        let added_due = Self::ensure_column(
            &conn,
            "players",
            "next_due_at",
            "INTEGER NOT NULL DEFAULT 0",
        )?;
        Self::ensure_column(&conn, "players", "miss", "INTEGER NOT NULL DEFAULT 0")?;
        conn.execute_batch("CREATE INDEX IF NOT EXISTS idx_players_due ON players (next_due_at);")
            .context("创建 next_due_at 索引失败")?;
        Self::init_counters(&conn)?;
        Ok(Self {
            conn,
            schedule: Schedule::default(),
            in_batch: false,
            needs_due_backfill: added_due,
        })
    }

    /// 缺列时补一列，返回是否真的 ALTER 过。
    fn ensure_column(conn: &Connection, table: &str, column: &str, decl: &str) -> Result<bool> {
        let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
        let names: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<rusqlite::Result<_>>()?;
        if names.iter().any(|name| name == column) {
            return Ok(false);
        }
        conn.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {column} {decl};"))
            .with_context(|| format!("为 {table} 补列 {column} 失败"))?;
        Ok(true)
    }

    /// 初始化计数器。只在 `meta` 还没有 `battles` 行时做一次全表 COUNT。
    fn init_counters(conn: &Connection) -> Result<()> {
        let seeded: i64 = conn.query_row(
            "SELECT COUNT(*) FROM meta WHERE k = 'battles'",
            [],
            |row| row.get(0),
        )?;
        if seeded > 0 {
            return Ok(());
        }
        conn.execute(
            "INSERT OR IGNORE INTO meta (k, v) VALUES ('battles', (SELECT COUNT(*) FROM battles))",
            [],
        )
        .context("初始化 battles 计数失败")?;
        conn.execute_batch(
            "INSERT OR IGNORE INTO battle_maps (map_name) SELECT DISTINCT map_name FROM battles;",
        )
        .context("初始化地图字典失败")?;
        Ok(())
    }

    /// 设置调度参数。老库第一次调用时按真实窗口回填 `next_due_at`，
    /// 保证升级瞬间的「到期集合」和旧口径一致（约 6h 前的玩家），不会突然全量到期。
    pub fn set_schedule(&mut self, schedule: Schedule) -> Result<()> {
        self.schedule = Schedule {
            base_secs: schedule.base_secs.max(0),
            hot_secs: schedule.hot_secs.max(0),
            hot_tier: schedule.hot_tier,
            max_miss: schedule.max_miss.max(0),
        };
        if self.needs_due_backfill {
            self.conn
                .execute(
                    "UPDATE players SET next_due_at = CASE
                         WHEN last_crawled_at = 0 THEN 0
                         WHEN tier >= ?1 THEN last_crawled_at + ?2
                         ELSE last_crawled_at + ?3
                     END",
                    params![self.schedule.hot_tier, self.schedule.hot_secs, self.schedule.base_secs],
                )
                .context("回填 next_due_at 失败")?;
            self.needs_due_backfill = false;
        }
        Ok(())
    }

    /// 当前调度参数。
    pub fn schedule(&self) -> Schedule {
        self.schedule
    }

    /// 开启批量事务。已在内层时为空操作，便于调用方无脑包一层。
    pub fn begin_batch(&mut self) -> Result<()> {
        if !self.in_batch {
            self.conn.execute_batch("BEGIN")?;
            self.in_batch = true;
        }
        Ok(())
    }

    /// 提交批量事务（未开启时为空操作）。
    pub fn commit_batch(&mut self) -> Result<()> {
        if self.in_batch {
            self.conn.execute_batch("COMMIT")?;
            self.in_batch = false;
        }
        Ok(())
    }

    /// 是否处于批量事务中。
    pub fn in_batch(&self) -> bool {
        self.in_batch
    }

    /// 直接访问底层连接（测试用）。
    #[cfg(test)]
    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    // -----------------------------------------------------------------------
    // 玩家队列
    // -----------------------------------------------------------------------

    /// 插入玩家（已存在则忽略），返回新增条数。
    ///
    /// 处于批量事务中时不再自开事务，直接复用外层的事务。
    pub fn enqueue_players<'a, I>(&mut self, tags: I) -> Result<usize>
    where
        I: IntoIterator<Item = &'a str>,
    {
        const SQL: &str =
            "INSERT OR IGNORE INTO players (tag, tier, last_crawled_at) VALUES (?1, 0, 0)";
        let tags: Vec<String> = tags
            .into_iter()
            .map(normalize_tag)
            .filter(|tag| !tag.is_empty())
            .collect();
        if tags.is_empty() {
            return Ok(0);
        }

        let inserted = if self.in_batch {
            let mut stmt = self.conn.prepare(SQL)?;
            let mut inserted = 0usize;
            for tag in &tags {
                inserted += stmt.execute(params![tag])?;
            }
            inserted
        } else {
            let tx = self.conn.transaction()?;
            let mut inserted = 0usize;
            {
                let mut stmt = tx.prepare(SQL)?;
                for tag in &tags {
                    inserted += stmt.execute(params![tag])?;
                }
            }
            tx.commit()?;
            inserted
        };
        Ok(inserted)
    }

    /// 更新玩家最新排位段位（覆盖写：段位会升降，保留历史最高会让队列失真）。
    ///
    /// **只更新已在队列中的玩家**，不新建行——否则任何被解析出段位的玩家都会
    /// 悄悄混进抓取队列，`min_enqueue_tier` 的门槛就形同虚设。
    pub fn set_player_tier(&mut self, tag: &str, tier: i64) -> Result<()> {
        let tag = normalize_tag(tag);
        self.conn.execute(
            "UPDATE players SET tier = ?2 WHERE tag = ?1",
            params![tag, tier],
        )?;
        Ok(())
    }

    /// 取出本轮最该抓的玩家。
    ///
    /// 排序键是 `next_due_at`（每个玩家自己的下次到期时间），而不是进程级的
    /// 全局刷新窗口：高段位玩家由 [`Schedule::hot_secs`] 决定 1h 回访，
    /// 连续无产出的玩家按 `miss` 成倍退避。因此不需要「热玩家轮 / 常规轮」
    /// 交替，一个队列就能同时表达两种节奏。
    ///
    /// `next_due_at = 0` 表示从未抓取，永远排最前；段位只用于同一到期时刻
    /// 内部的次序（`tier DESC`）。把 `tier` 放在首位会让高段位玩家永久占住
    /// 队头，这正是旧实现 `ORDER BY tier DESC, last_crawled_at ASC` 的病根。
    pub fn next_crawl_batch(&self, limit: usize) -> Result<Vec<String>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let now = Utc::now().timestamp();
        let mut stmt = self.conn.prepare(
            "SELECT tag FROM players
              WHERE next_due_at <= ?2
              ORDER BY next_due_at ASC, tier DESC, tag ASC
              LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64, now], |row| row.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// 热玩家批次：只从段位 >= `min_tier` 的玩家中取到期者。
    ///
    /// 窗口依旧由每个玩家自己的 `next_due_at` 决定（高段位默认 1h），
    /// 这里只是额外按段位过滤，供手工 `--hot` 调用；常驻循环里不再需要它。
    pub fn next_hot_batch(&self, limit: usize, min_tier: i64) -> Result<Vec<String>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let now = Utc::now().timestamp();
        let mut stmt = self.conn.prepare(
            "SELECT tag FROM players
              WHERE tier >= ?3 AND next_due_at <= ?2
              ORDER BY next_due_at ASC, tier DESC, tag ASC
              LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64, now, min_tier], |row| {
            row.get::<_, String>(0)
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// 标记玩家最近一次抓取，并算出下次到期时间。
    ///
    /// 单条 UPDATE，语句级原子。**所有拿到 HTTP 响应的结局都必须调用它**——
    /// 2xx（含 battlelog 为空、全被过滤、全重复）、404 不存在、4xx 被拒都算
    /// 「这个 Tag 已经问过了」；只有超时 / 429 / 5xx 这类临时失败才保留待重试。
    ///
    /// `new_battles` 是本轮该玩家贡献的新对局数：
    /// * `> 0` 说明还在打，`miss` 归零，下次按基准窗口回访；
    /// * `= 0`（含 404）说明沉默，`miss + 1`，间隔成倍拉长，上限 `max_miss`。
    ///
    /// 用退避而不是踢出队列，是为了保留召回：玩家掉段后打回来、
    /// 或者重新活跃，最多 `(max_miss + 1) × 基准` 就会被重新捡起来。
    ///
    /// 精确匹配失败时按大小写兜底再试一次：历史版本可能写入过非规范 Tag，
    /// 若这里静默更新 0 行，该玩家就会永远留在队头被反复拉取。
    pub fn mark_crawled(&mut self, tag: &str, ts: i64, new_battles: usize) -> Result<()> {
        const SET: &str = "UPDATE players SET
                last_crawled_at = ?2,
                miss = CASE WHEN ?3 > 0 THEN 0 ELSE MIN(miss + 1, ?4) END,
                next_due_at = ?2 + (CASE WHEN tier >= ?5 THEN ?6 ELSE ?7 END)
                             * (1 + CASE WHEN ?3 > 0 THEN 0 ELSE MIN(miss + 1, ?4) END)
             WHERE ";
        let tag = normalize_tag(tag);
        let sched = self.schedule;
        let values = params![
            tag,
            ts,
            new_battles as i64,
            sched.max_miss,
            sched.hot_tier,
            sched.hot_secs,
            sched.base_secs
        ];
        let mut changed = self
            .conn
            .execute(&format!("{SET}tag = ?1"), values)?;
        if changed == 0 {
            changed = self
                .conn
                .execute(&format!("{SET}UPPER(tag) = UPPER(?1)"), values)?;
        }
        if changed == 0 {
            warn!(tag = %tag, "玩家不在抓取队列中，时间戳未写入");
        }
        Ok(())
    }

    /// 记录一次 404（玩家不存在），供事后分析死号构成。
    ///
    /// 顺手把这个 tag 在 `players` 里的最后已知段位抄过来：如果 404 的号
    /// 明显扎堆在 19~22 段，那更可能是封号（排位操纵/代打），而不是随机删号。
    /// 只写观测表，不影响调度。
    pub fn record_dead_tag(&mut self, tag: &str, ts: i64) -> Result<()> {
        let tag = normalize_tag(tag);
        self.conn.execute(
            "INSERT INTO dead_tags (tag, last_tier, first_seen_at, last_seen_at, hits)
             SELECT tag, tier, ?2, ?2, 1 FROM players WHERE UPPER(tag) = UPPER(?1)
             ON CONFLICT(tag) DO UPDATE SET
                 last_tier     = excluded.last_tier,
                 last_seen_at  = excluded.last_seen_at,
                 hits          = hits + 1",
            params![tag, ts],
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // 对局清洗与入库
    // -----------------------------------------------------------------------

    /// 清洗并写入一条 battlelog 条目。
    ///
    /// `observer_tag` 是这份 battlelog 的所属玩家：API 只给出「该玩家的胜负」，
    /// 必须靠它判断哪一队是胜方。
    pub fn ingest_battle(
        &mut self,
        item: &BattleItem,
        observer_tag: &str,
        filter: &IngestFilter,
    ) -> Result<IngestOutcome> {
        if !item.is_ranked_3v3() {
            return Ok(IngestOutcome::Filtered(FilterReason::NotRanked));
        }
        if item.is_draw() {
            return Ok(IngestOutcome::Filtered(FilterReason::Draw));
        }

        let teams = match item.teams() {
            Some(t) => t,
            None => return Ok(IngestOutcome::Filtered(FilterReason::Malformed("teams"))),
        };
        if teams.len() != 2 || teams.iter().any(|t| t.len() != 3) {
            return Ok(IngestOutcome::Filtered(FilterReason::Malformed("not_3v3")));
        }

        let battle_time = match parse_battle_time(&item.battle_time) {
            Some(t) => t,
            None => return Ok(IngestOutcome::Filtered(FilterReason::Malformed("battle_time"))),
        };
        if battle_time < filter.season_start {
            return Ok(IngestOutcome::Filtered(FilterReason::BeforeSeason));
        }

        let avg_tier = item.average_tier().unwrap_or(0);
        if avg_tier > 0 && avg_tier < filter.min_tier {
            return Ok(IngestOutcome::Filtered(FilterReason::BelowTier));
        }

        let map_name = match item.event.map.as_deref().map(str::trim) {
            Some(m) if !m.is_empty() => m.to_string(),
            _ => return Ok(IngestOutcome::Filtered(FilterReason::Malformed("map"))),
        };
        // 排位赛的 event.mode 是 soloRanked，真正的玩法在 battle.mode
        let mode = item
            .battle
            .mode
            .as_deref()
            .or(item.event.mode.as_deref())
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or("unknown")
            .to_string();

        let observer = normalize_tag(observer_tag);
        let observer_team = match teams
            .iter()
            .position(|team| team.iter().any(|p| normalize_tag(&p.tag) == observer))
        {
            Some(idx) => idx,
            None => return Ok(IngestOutcome::Filtered(FilterReason::Malformed("observer"))),
        };

        let observer_won = match item.battle.result.as_deref() {
            Some(r) if r.eq_ignore_ascii_case("victory") => true,
            Some(r) if r.eq_ignore_ascii_case("defeat") => false,
            _ => return Ok(IngestOutcome::Filtered(FilterReason::Malformed("result"))),
        };
        let winner_idx = if observer_won {
            observer_team
        } else {
            1 - observer_team
        };

        let mut tags: Vec<String> = Vec::with_capacity(6);
        let mut brawler_names: Vec<(i64, String)> = Vec::new();
        let mut team_ids: Vec<Vec<i64>> = Vec::with_capacity(2);
        // 本局解析出的玩家段位，用于回写 players.tier
        let mut tier_updates: Vec<(String, i64)> = Vec::with_capacity(6);
        // 只有达到入队门槛的玩家才进入雪球队列
        let mut to_enqueue: Vec<String> = Vec::with_capacity(6);

        for team in teams {
            let mut ids = Vec::with_capacity(team.len());
            for p in team {
                if p.brawler.id <= 0 {
                    return Ok(IngestOutcome::Filtered(FilterReason::Malformed("brawler_id")));
                }
                let tag = normalize_tag(&p.tag);
                if tag.is_empty() {
                    return Ok(IngestOutcome::Filtered(FilterReason::Malformed("player_tag")));
                }
                if let Some(tier) = crate::models::api::ranked_tier_of(p) {
                    if tier >= filter.min_enqueue_tier {
                        to_enqueue.push(tag.clone());
                    }
                    tier_updates.push((tag.clone(), tier));
                }
                tags.push(tag);
                ids.push(p.brawler.id);
                if let Some(name) = p.brawler.name.as_deref() {
                    let name = name.trim();
                    if !name.is_empty() {
                        brawler_names.push((p.brawler.id, name.to_string()));
                    }
                }
            }
            team_ids.push(ids);
        }

        let winners = team_ids[winner_idx].clone();
        let losers = team_ids[1 - winner_idx].clone();

        let battle_hash = compute_battle_hash(&item.battle_time, &tags);
        let row = BattleRow {
            battle_hash,
            battle_time: item.battle_time.trim().to_string(),
            mode,
            map_name,
            avg_tier,
            winners,
            losers,
        };

        if self.insert_battle(&row)? {
            self.upsert_brawler_names(&brawler_names)?;
            // 先入队再写段位：set_player_tier 只更新已入队的玩家，
            // 这样未达门槛的玩家不会因为「被解析出段位」而混进队列
            self.enqueue_players(to_enqueue.iter().map(String::as_str))?;
            for (tag, tier) in &tier_updates {
                self.set_player_tier(tag, *tier)?;
            }
            debug!(
                map = %row.map_name,
                hash = %row.battle_hash,
                tier = avg_tier,
                enqueued = to_enqueue.len(),
                "对局入库"
            );
            Ok(IngestOutcome::Inserted(tags))
        } else {
            Ok(IngestOutcome::Duplicate)
        }
    }

    /// 写入一条对局；主键冲突返回 `false`。
    pub fn insert_battle(&mut self, row: &BattleRow) -> Result<bool> {
        let winners_json = serde_json::to_string(&row.winners).context("序列化胜方英雄失败")?;
        let losers_json = serde_json::to_string(&row.losers).context("序列化败方英雄失败")?;
        let changed = self.conn.execute(
            "INSERT OR IGNORE INTO battles
                (battle_hash, battle_time, mode, map_name, avg_tier, winners_json, losers_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                row.battle_hash,
                row.battle_time,
                row.mode,
                row.map_name,
                row.avg_tier,
                winners_json,
                losers_json
            ],
        )?;
        Ok(changed > 0)
    }

    /// 回填英雄名称字典（批量事务中复用外层事务）。
    pub fn upsert_brawler_names(&mut self, names: &[(i64, String)]) -> Result<()> {
        if names.is_empty() {
            return Ok(());
        }
        const SQL: &str = "INSERT INTO brawlers (id, name) VALUES (?1, ?2)
             ON CONFLICT(id) DO UPDATE SET name = excluded.name";
        if self.in_batch {
            let mut stmt = self.conn.prepare(SQL)?;
            for (id, name) in names {
                stmt.execute(params![id, name])?;
            }
            return Ok(());
        }
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(SQL)?;
            for (id, name) in names {
                stmt.execute(params![id, name])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// 读取英雄字典。
    pub fn brawler_dict(&self) -> Result<HashMap<i64, String>> {
        let mut stmt = self.conn.prepare("SELECT id, name FROM brawlers")?;
        let rows = stmt.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))?;
        let mut map = HashMap::new();
        for row in rows {
            let (id, name) = row?;
            map.insert(id, name);
        }
        Ok(map)
    }

    /// 加载全部对局（供分析引擎消费）。
    pub fn load_battles(&self) -> Result<Vec<BattleRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT battle_hash, battle_time, mode, map_name, avg_tier, winners_json, losers_json
             FROM battles",
        )?;
        let rows = stmt.query_map([], row_to_battle)?;

        let mut out = Vec::new();
        for row in rows {
            let raw = row?;
            out.push(raw);
        }
        Ok(out)
    }

    /// 统计信息。
    ///
    /// `pending_players` 与 `due_players` 刻意分开：
    /// * `pending_players` = 从未抓取过（`last_crawled_at = 0`），
    ///   每轮抓完必须真实下降，否则说明状态没写回去；
    /// * `due_players` = 与 [`Self::next_crawl_batch`] 完全相同的口径，
    ///   用于判断「本轮到底还有没有人可抓」。
    pub fn stats(&self) -> Result<DbStats> {
        let count = |sql: &str| -> Result<i64> {
            let v: i64 = self.conn.query_row(sql, [], |r| r.get(0))?;
            Ok(v)
        };
        let due_players: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM players WHERE next_due_at <= ?1",
            params![Utc::now().timestamp()],
            |r| r.get(0),
        )?;
        Ok(DbStats {
            players: count("SELECT COUNT(*) FROM players")?,
            pending_players: count("SELECT COUNT(*) FROM players WHERE last_crawled_at = 0")?,
            due_players,
            // 由触发器维护，不再每轮扫 1000 万行。
            battles: count("SELECT v FROM meta WHERE k = 'battles'")?,
            maps: count("SELECT COUNT(*) FROM battle_maps")?,
            dead_tags: count("SELECT COUNT(*) FROM dead_tags")?,
        })
    }

    /// 清空所有业务数据（`mock` 重建场景使用）。
    pub fn clear(&mut self) -> Result<()> {
        self.conn
            .execute_batch(
                "DELETE FROM battles;
                 DELETE FROM brawlers;
                 DELETE FROM battle_maps;
                 UPDATE meta SET v = 0 WHERE k = 'battles';",
            )
            .context("清空数据失败")?;
        Ok(())
    }
}

/// 从查询结果还原 `BattleRow`（JSON 字段在此阶段保持字符串，稍后统一解析）。
fn row_to_battle(row: &Row<'_>) -> rusqlite::Result<BattleRow> {
    let winners_json: String = row.get(5)?;
    let losers_json: String = row.get(6)?;
    let parse = |raw: &str, col: &str| -> rusqlite::Result<Vec<i64>> {
        serde_json::from_str(raw).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(
                0,
                rusqlite::types::Type::Text,
                Box::new(std::io::Error::other(format!("{col} 解析失败: {e}"))),
            )
        })
    };
    Ok(BattleRow {
        battle_hash: row.get(0)?,
        battle_time: row.get(1)?,
        mode: row.get(2)?,
        map_name: row.get(3)?,
        avg_tier: row.get(4)?,
        winners: parse(&winners_json, "winners_json")?,
        losers: parse(&losers_json, "losers_json")?,
    })
}

/// 规范化玩家 Tag：去空白、统一大写、保证以 `#` 开头。
pub fn normalize_tag(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let body = trimmed.trim_start_matches('#').to_ascii_uppercase();
    format!("#{body}")
}

/// 计算对局去重哈希：`SHA256(battle_time | 字典序排序后的 tag 列表)`。
///
/// 与传入顺序无关，是「同一局被 6 份 battlelog 重复抓到」场景下的唯一去重键。
pub fn compute_battle_hash(battle_time: &str, tags: &[String]) -> String {
    let mut sorted: Vec<String> = tags.iter().map(|t| normalize_tag(t)).collect();
    sorted.sort();
    sorted.dedup();

    let mut hasher = Sha256::new();
    hasher.update(battle_time.trim().as_bytes());
    hasher.update(b"|");
    hasher.update(sorted.join(",").as_bytes());
    hex::encode(hasher.finalize())
}

/// 解析 Supercell 的 `battleTime`（`20260701T123456.000Z`）。
///
/// 注意：末尾的 `Z` 在格式串里是字面量，`DateTime::parse_from_str` 会因缺少时区而失败，
/// 因此先按 `NaiveDateTime` 解析，再显式标记为 UTC。
pub fn parse_battle_time(raw: &str) -> Option<DateTime<Utc>> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    for fmt in ["%Y%m%dT%H%M%S%.3fZ", "%Y%m%dT%H%M%SZ"] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(raw, fmt) {
            return Some(ndt.and_utc());
        }
    }
    warn!(value = raw, "无法解析 battleTime");
    None
}

/// 把 `battleTime` 格式化成 API 同款字符串（mock 生成器使用）。
pub fn format_battle_time(dt: &DateTime<Utc>) -> String {
    dt.format("%Y%m%dT%H%M%S%.3fZ").to_string()
}

pub mod mock;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::api::{Battle, BattlePlayer, Brawler, Event};

    fn filter() -> IngestFilter {
        IngestFilter {
            min_tier: 16,
            min_enqueue_tier: 15,
            season_start: DateTime::parse_from_rfc3339("2026-09-01T00:00:00Z")
                .unwrap()
                .with_timezone(&Utc),
        }
    }

    /// 构造一名玩家：`tier` 走排位 battlelog 的 `brawler.trophies` 字段（1~22）。
    fn player(tag: &str, brawler_id: i64, tier: i64) -> BattlePlayer {
        BattlePlayer {
            tag: tag.to_string(),
            name: Some(format!("P{tag}")),
            rank: None,
            brawler: Brawler {
                id: brawler_id,
                name: Some(format!("B{brawler_id}")),
                power: Some(11),
                trophies: Some(tier),
                rank: None,
            },
        }
    }

    /// 构造一局：team_a 胜利（observer 在 team_a）。
    fn battle_item(time: &str, team_a: [&str; 3], team_b: [&str; 3], a_wins: bool) -> BattleItem {
        BattleItem {
            battle_time: time.to_string(),
            event: Event {
                id: Some(1),
                mode: Some("soloRanked".into()),
                map: Some("Center Stage".into()),
            },
            battle: Battle {
                mode: Some("brawlBall".into()),
                battle_type: Some("soloRanked".into()),
                result: Some(if a_wins { "victory" } else { "defeat" }.into()),
                teams: Some(vec![
                    team_a
                        .iter()
                        .enumerate()
                        .map(|(i, t)| player(t, 16000000 + i as i64, 18))
                        .collect(),
                    team_b
                        .iter()
                        .enumerate()
                        .map(|(i, t)| player(t, 16000010 + i as i64, 18))
                        .collect(),
                ]),
                ..Default::default()
            },
            battle_type: None,
        }
    }

    #[test]
    fn battle_hash_is_order_independent() {
        let tags = vec![
            "#AAA".to_string(),
            "#BBB".to_string(),
            "#CCC".to_string(),
            "#DDD".to_string(),
            "#EEE".to_string(),
            "#FFF".to_string(),
        ];
        let mut shuffled = tags.clone();
        shuffled.reverse();
        shuffled.swap(1, 4);

        let h1 = compute_battle_hash("20261012T101112.000Z", &tags);
        let h2 = compute_battle_hash("20261012T101112.000Z", &shuffled);
        assert_eq!(h1, h2, "6 个 tag 顺序不同必须得到同一哈希");
        assert_eq!(h1.len(), 64, "SHA-256 十六进制摘要长度应为 64");
    }

    #[test]
    fn battle_hash_depends_on_time() {
        let tags = vec!["#AAA".to_string(), "#BBB".to_string()];
        assert_ne!(
            compute_battle_hash("20261012T101112.000Z", &tags),
            compute_battle_hash("20261012T101113.000Z", &tags)
        );
    }

    #[test]
    fn tag_normalization_is_case_and_prefix_insensitive() {
        assert_eq!(normalize_tag(" 2pylq "), "#2PYLQ");
        assert_eq!(normalize_tag("#2PYLQ"), "#2PYLQ");
        assert_eq!(normalize_tag(""), "");
    }

    #[test]
    fn duplicate_battle_is_ignored() {
        let mut db = Db::open_in_memory().unwrap();
        let f = filter();
        let item = battle_item(
            "20261012T101112.000Z",
            ["#A1", "#A2", "#A3"],
            ["#B1", "#B2", "#B3"],
            true,
        );

        // 分别以 6 名玩家的视角各入库一次
        for tag in ["#A1", "#A2", "#A3", "#B1", "#B2", "#B3"] {
            let mut item = item.clone();
            if tag.starts_with("#B") {
                item.battle.result = Some("defeat".into());
            }
            let outcome = db.ingest_battle(&item, tag, &f).unwrap();
            if tag == "#A1" {
                assert!(matches!(outcome, IngestOutcome::Inserted(_)));
            } else {
                assert_eq!(outcome, IngestOutcome::Duplicate, "{tag} 视角应判为重复");
            }
        }
        assert_eq!(db.stats().unwrap().battles, 1);
    }

    #[test]
    fn winner_team_is_derived_from_observer_result() {
        let mut db = Db::open_in_memory().unwrap();
        let f = filter();
        // observer 在 B 队且 result=defeat -> 胜方应为 A 队
        let item = battle_item(
            "20261012T101112.000Z",
            ["#A1", "#A2", "#A3"],
            ["#B1", "#B2", "#B3"],
            true,
        );
        let mut seen_from_b = item.clone();
        seen_from_b.battle.result = Some("defeat".into());
        db.ingest_battle(&seen_from_b, "#B1", &f).unwrap();

        let rows = db.load_battles().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].winners, vec![16000000, 16000001, 16000002]);
        assert_eq!(rows[0].losers, vec![16000010, 16000011, 16000012]);
    }

    #[test]
    fn filters_reject_bad_battles() {
        let mut db = Db::open_in_memory().unwrap();
        let f = filter();

        // 平局
        let mut draw = battle_item("20261012T101112.000Z", ["#A1", "#A2", "#A3"], ["#B1", "#B2", "#B3"], true);
        draw.battle.result = Some("draw".into());
        assert_eq!(
            db.ingest_battle(&draw, "#A1", &f).unwrap(),
            IngestOutcome::Filtered(FilterReason::Draw)
        );

        // 友谊赛
        let mut friendly = battle_item("20261012T101112.000Z", ["#A1", "#A2", "#A3"], ["#B1", "#B2", "#B3"], true);
        friendly.battle.battle_type = Some("friendly".into());
        assert_eq!(
            db.ingest_battle(&friendly, "#A1", &f).unwrap(),
            IngestOutcome::Filtered(FilterReason::NotRanked)
        );

        // 赛季前的旧数据
        let old = battle_item("20260101T101112.000Z", ["#A1", "#A2", "#A3"], ["#B1", "#B2", "#B3"], true);
        assert_eq!(
            db.ingest_battle(&old, "#A1", &f).unwrap(),
            IngestOutcome::Filtered(FilterReason::BeforeSeason)
        );

        // 低段位（钻石 I = 10 < 传奇 I = 16）
        let mut low = battle_item("20261012T101112.000Z", ["#A1", "#A2", "#A3"], ["#B1", "#B2", "#B3"], true);
        for team in low.battle.teams.as_mut().unwrap() {
            for p in team {
                p.brawler.trophies = Some(10);
            }
        }
        assert_eq!(
            db.ingest_battle(&low, "#A1", &f).unwrap(),
            IngestOutcome::Filtered(FilterReason::BelowTier)
        );

        assert_eq!(db.stats().unwrap().battles, 0);
    }

    #[test]
    fn inserted_battle_enqueues_all_six_players() {
        let mut db = Db::open_in_memory().unwrap();
        let f = filter();
        let item = battle_item("20261012T101112.000Z", ["#A1", "#A2", "#A3"], ["#B1", "#B2", "#B3"], true);
        db.ingest_battle(&item, "#A1", &f).unwrap();

        let stats = db.stats().unwrap();
        assert_eq!(stats.players, 6, "6 名玩家都应进入抓取队列");
        assert_eq!(stats.pending_players, 6);
        assert_eq!(db.brawler_dict().unwrap().len(), 6);
    }

    #[test]
    fn only_high_tier_players_are_enqueued() {
        let mut db = Db::open_in_memory().unwrap();
        let f = filter();
        // 段位：18 / 15 / 9 / 22 / 14 / 16
        let tiers = [18, 15, 9, 22, 14, 16];
        let mut item = battle_item(
            "20261012T101112.000Z",
            ["#A1", "#A2", "#A3"],
            ["#B1", "#B2", "#B3"],
            true,
        );
        let mut i = 0;
        for team in item.battle.teams.as_mut().unwrap() {
            for p in team {
                p.brawler.trophies = Some(tiers[i]);
                i += 1;
            }
        }
        db.ingest_battle(&item, "#A1", &f).unwrap();

        // 只有 >= 15 的 4 名玩家进入队列（18 / 15 / 22 / 16）
        assert_eq!(db.stats().unwrap().players, 4);
        let mut queued: Vec<String> = db.next_crawl_batch(10).unwrap();
        queued.sort();
        assert_eq!(queued, vec!["#A1", "#A2", "#B1", "#B3"]);
    }

    #[test]
    fn crawl_queue_prefers_higher_tier() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#LOW", "#MID", "#HIGH"]).unwrap();
        db.set_player_tier("#LOW", 5).unwrap();
        db.set_player_tier("#MID", 15).unwrap();
        db.set_player_tier("#HIGH", 22).unwrap();

        assert_eq!(
            db.next_crawl_batch(3).unwrap(),
            vec!["#HIGH".to_string(), "#MID".to_string(), "#LOW".to_string()]
        );
    }

    #[test]
    fn hot_batch_only_returns_high_tier_players() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#LOW", "#MID", "#HIGH"]).unwrap();
        db.set_player_tier("#LOW", 5).unwrap();
        db.set_player_tier("#MID", 18).unwrap();
        db.set_player_tier("#HIGH", 21).unwrap();

        assert_eq!(
            db.next_hot_batch(10, 19).unwrap(),
            vec!["#HIGH".to_string()]
        );
        assert_eq!(
            db.next_hot_batch(10, 18).unwrap(),
            vec!["#HIGH".to_string(), "#MID".to_string()]
        );
    }

    #[test]
    fn player_tier_is_overwritten_not_maxed() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#A"]).unwrap();
        db.set_player_tier("#A", 21).unwrap();
        // 段位会掉，覆盖写才反映「最新」
        db.set_player_tier("#A", 17).unwrap();
        let tier: i64 = db
            .connection()
            .query_row("SELECT tier FROM players WHERE tag = '#A'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(tier, 17);
    }

    #[test]
    fn crawl_queue_prefers_least_recently_crawled() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#A", "#B", "#C"]).unwrap();
        db.mark_crawled("#A", 1_000, 0).unwrap();
        db.mark_crawled("#B", 500, 0).unwrap();

        let batch = db.next_crawl_batch(2).unwrap();
        assert_eq!(batch, vec!["#C".to_string(), "#B".to_string()]);
    }

    /// 回归用例：高段位玩家抓过之后不能继续占住队头。
    ///
    /// 旧实现 `ORDER BY tier DESC, last_crawled_at ASC` 会让 tier=22 的玩家
    /// 每轮都排第一，即使刚刚抓过——这正是「每轮重复拉取同一批 Tag、
    /// `待抓取` 不下降」的根因。
    #[test]
    fn high_tier_crawled_player_does_not_block_fresh_player() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#PRO", "#NEW"]).unwrap();
        db.set_player_tier("#PRO", 22).unwrap();
        db.mark_crawled("#PRO", Utc::now().timestamp(), 2).unwrap();

        assert_eq!(
            db.next_crawl_batch(10).unwrap(),
            vec!["#NEW".to_string()],
            "刚抓过的高段位玩家必须让位给从未抓取的新玩家"
        );
    }

    /// 刷新窗口内的玩家不应该被重复拉取（队列规模小于单轮 limit 时的重复来源）。
    #[test]
    fn crawled_players_are_not_requeued_within_refresh_window() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#A", "#B"]).unwrap();
        let now = Utc::now().timestamp();
        db.mark_crawled("#A", now, 1).unwrap();
        db.mark_crawled("#B", now, 1).unwrap();

        assert!(
            db.next_crawl_batch(10).unwrap().is_empty(),
            "全部玩家都在刷新窗口内时不应返回任何 Tag"
        );
        assert_eq!(db.stats().unwrap().due_players, 0);
    }

    /// 刷新窗口过去之后，最久没抓的玩家重新排队（保证长跑循环能持续刷新数据）。
    #[test]
    fn stale_players_are_requeued_after_refresh_window() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#FRESH", "#OLD", "#OLDER"]).unwrap();
        let now = Utc::now().timestamp();
        db.mark_crawled("#FRESH", now - 60, 1).unwrap();
        db.mark_crawled("#OLD", now - 7 * 3600, 1).unwrap();
        db.mark_crawled("#OLDER", now - 9 * 3600, 1).unwrap();

        assert_eq!(
            db.next_crawl_batch(10).unwrap(),
            vec!["#OLDER".to_string(), "#OLD".to_string()],
            "只有超过刷新间隔（默认 6h）的玩家才会回来，且更旧的优先"
        );
    }

    /// 连续没有新对局的玩家按倍数退避，一旦重新产出立刻回到基准窗口。
    #[test]
    fn silent_players_back_off_and_recover() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#SILENT"]).unwrap();
        let now = Utc::now().timestamp();
        let next_due = |db: &Db| -> i64 {
            db.connection()
                .query_row("SELECT next_due_at FROM players WHERE tag = '#SILENT'", [], |r| {
                    r.get(0)
                })
                .unwrap()
        };

        db.mark_crawled("#SILENT", now, 0).unwrap();
        assert_eq!(next_due(&db), now + 2 * 6 * 3600, "第一次沉默：2× 基准窗口");

        db.mark_crawled("#SILENT", now, 0).unwrap();
        assert_eq!(next_due(&db), now + 3 * 6 * 3600, "第二次沉默：3× 基准窗口");

        db.mark_crawled("#SILENT", now, 4).unwrap();
        assert_eq!(next_due(&db), now + 6 * 3600, "有新对局后回到基准窗口");
        let miss: i64 = db
            .connection()
            .query_row("SELECT miss FROM players WHERE tag = '#SILENT'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(miss, 0, "有产出要把 miss 归零");
    }

    /// 高段位玩家用更短的窗口，且同样参与退避。
    #[test]
    fn hot_tier_players_get_shorter_window() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#HOT", "#NORMAL"]).unwrap();
        db.set_player_tier("#HOT", 20).unwrap();
        db.set_player_tier("#NORMAL", 10).unwrap();
        let now = Utc::now().timestamp();
        db.mark_crawled("#HOT", now, 1).unwrap();
        db.mark_crawled("#NORMAL", now, 1).unwrap();

        let due: i64 = db
            .connection()
            .query_row(
                "SELECT next_due_at FROM players WHERE tag = '#HOT'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(due, now + 3600, "段位 >= 19 默认 1h 回访");
        let due: i64 = db
            .connection()
            .query_row(
                "SELECT next_due_at FROM players WHERE tag = '#NORMAL'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(due, now + 6 * 3600, "常规玩家仍是 6h");
    }

    /// `待抓取` 口径必须真实反映「还没问过的 Tag」，抓完要下降。
    #[test]
    fn pending_stat_drops_after_marking() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#A", "#B", "#C"]).unwrap();

        let before = db.stats().unwrap();
        assert_eq!((before.pending_players, before.due_players), (3, 3));

        db.mark_crawled("#A", Utc::now().timestamp(), 0).unwrap();
        let after = db.stats().unwrap();
        assert_eq!(after.pending_players, 2, "抓过的玩家不再计入待抓取");
        assert_eq!(after.due_players, 2, "刷新窗口内也不再计入本轮可抓");
        assert_eq!(after.players, 3, "总数不变");
    }

    /// 404 死号同样会被标记，因此不会在下一轮继续排在最前面。
    #[test]
    fn dead_tag_leaves_the_queue_head_after_marking() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#DEAD", "#ALIVE"]).unwrap();
        db.set_player_tier("#DEAD", 22).unwrap();

        // 第一轮：死号段位最高，排第一
        assert_eq!(db.next_crawl_batch(1).unwrap(), vec!["#DEAD".to_string()]);
        // 404 之后必须标记
        db.mark_crawled("#DEAD", Utc::now().timestamp(), 0).unwrap();
        // 第二轮：轮到另一个玩家，而不是再问一次死号
        assert_eq!(db.next_crawl_batch(1).unwrap(), vec!["#ALIVE".to_string()]);
    }

    /// 404 死号会被单独存档，段位取自 players 里的最后已知值。
    #[test]
    fn dead_tags_are_archived_with_last_known_tier() {
        let mut db = Db::open_in_memory().unwrap();
        db.enqueue_players(["#DEAD"]).unwrap();
        db.set_player_tier("#DEAD", 21).unwrap();

        db.record_dead_tag("#dead", 1_000).unwrap();
        db.record_dead_tag("#DEAD", 2_000).unwrap();

        let (tag, tier, hits, first, last): (String, i64, i64, i64, i64) = db
            .connection()
            .query_row(
                "SELECT tag, last_tier, hits, first_seen_at, last_seen_at FROM dead_tags",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .unwrap();
        assert_eq!(tag, "#DEAD", "大小写不同也要归到同一行");
        assert_eq!(tier, 21, "记录最后已知段位");
        assert_eq!(hits, 2, "重复 404 只累加 hits");
        assert_eq!((first, last), (1_000, 2_000));
        assert_eq!(db.stats().unwrap().dead_tags, 1);
    }

    /// 历史数据里可能存在非规范大小写的 Tag，标记必须照样生效。
    #[test]
    fn mark_crawled_tolerates_legacy_tag_casing() {
        let mut db = Db::open_in_memory().unwrap();
        db.connection()
            .execute(
                "INSERT INTO players (tag, tier, last_crawled_at) VALUES ('#legacyTag', 0, 0)",
                [],
            )
            .unwrap();

        db.mark_crawled("#LEGACYTAG", 1_700_000_000, 1).unwrap();
        let ts: i64 = db
            .connection()
            .query_row(
                "SELECT last_crawled_at FROM players WHERE tag = '#legacyTag'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(ts, 1_700_000_000, "大小写不一致也要能写回时间戳");
    }
}
