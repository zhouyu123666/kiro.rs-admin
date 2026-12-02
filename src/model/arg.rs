use clap::Parser;

/// Anthropic <-> Kiro API 客户端
#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
pub struct Args {
    /// 配置文件路径
    #[arg(short, long)]
    pub config: Option<String>,

    /// 凭证文件路径
    #[arg(long)]
    pub credentials: Option<String>,

    /// 预览重复凭据（按完整 refreshToken / kiroApiKey 判定），不启动服务
    #[arg(long)]
    pub deduplicate_credentials: bool,

    /// 执行上一步预览的清理（自动备份）；执行前请先停止所有写入进程
    #[arg(long, requires = "deduplicate_credentials")]
    pub apply_credential_dedup: bool,
}
