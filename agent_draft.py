from typing import List, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

# ==========================================
# 1. 详细的 GitHub 服务模拟
# ==========================================
class GitHubService:
    def get_pr_files(self, repo: str, pr_num: int) -> List[str]:
        # 伪代码: 请求 Github API 获取文件列表
        # files = github_api.get_pr_files(repo, pr_num)
        print(f"Fetching files for {repo} PR #{pr_num}...")
        return ["src/main.py", "config/app-config.yaml", "env/uat.properties", "README.md"]

    def get_contents_for_comparison(self, repo: str, config_candidates: List[str]) -> List[Dict[str, Any]]:
        configs_to_compare = []
        for file_path in config_candidates:
            # 伪代码：根据文件路径从不同分支抓取代码
            # uat_content = github_api.get_file_content(repo, path=file_path, ref="uat")
            # prod_content = github_api.get_file_content(repo, path=file_path, ref="prod")
            
            print(f"Fetching UAT/PROD contents for: {file_path}")
            configs_to_compare.append({
                "file_path": file_path,
                "uat_content": "flags:\n  maxNumWorkers: 20\n  region: europe-west2", # 模拟数据
                "prod_content": "flags:\n  maxNumWorkers: 10\n  region: europe-west1", # 模拟数据
            })
        return configs_to_compare

    def upsert_comment(self, repo: str, pr_num: int, markdown: str):
        print(f"--- Posting to {repo} PR #{pr_num} ---\n{markdown}")

# ==========================================
# 2. 改进后的探测链 (Detector)
# ==========================================
llm = ChatOpenAI(model="gpt-4o")

detector_prompt = ChatPromptTemplate.from_template(
    "你是一个代码审查助手。请从以下本次 PR 修改的文件列表中，挑选出所有的『配置文件』（如 .yaml, .json, .properties等）。\n"
    "文件列表: {files}\n"
    "请仅以 JSON 数组格式返回配置文件路径，例如: ['config.yaml', 'env.properties']"
)
detector_chain = detector_prompt | llm | JsonOutputParser()

# ==========================================
# 3. 结果对比链 (Comparer) 
# ==========================================
# 基于用户提供的 JSON 结构进行设计
comparer_prompt = ChatPromptTemplate.from_template(
    "作为配置专家，对比以下 UAT 和 PROD 环境的内容并识别差异。\n"
    "UAT 内容:\n{uat_content}\n\n"
    "PROD 内容:\n{prod_content}\n"
    "请输出如下结构的 JSON 差异数据：\n"
    "{{\n"
    "  'summary': {{ 'only_uat_count': 0, 'only_prod_count': 0, 'mismatch_count': 0, 'total_diff_count': 0 }},\n"
    "  'diff': {{\n"
    "    'only_uat': [{{ 'key': '...', 'uat_value': '...', 'note': '...', 'suggestion': '...' }}],\n"
    "    'only_prod': [{{ 'key': '...', 'prod_value': '...', 'note': '...', 'suggestion': '...' }}],\n"
    "    'mismatch': [{{ 'key': '...', 'uat_value': '...', 'prod_value': '...', 'note': '...', 'suggestion': '...' }}]\n"
    "  }}\n"
    "}}"
)
comparer_chain = comparer_prompt | llm | JsonOutputParser()

# ==========================================
# 4. 三表格渲染逻辑 (Renderer)
# ==========================================
def render_3_tables(data: Dict[str, Any]) -> str:
    # 辅助函数：将 JSON 差异转化为 3 张 Markdown 表格
    diff = data.get("diff", {})
    markdown = "### 🔍 环境配置比对报告\n\n"
    
    # 表格 1: 仅 UAT 存在
    markdown += "#### 1️⃣ 仅 UAT 存在的配置 (Missing in PROD)\n"
    if diff.get("only_uat"):
        markdown += "| Key | UAT Value | Note | Suggestion |\n|---|---|---|---|\n"
        for item in diff["only_uat"]:
            markdown += f"| {item['key']} | {item['uat_value']} | {item['note']} | {item['suggestion']} |\n"
    else:
        markdown += "_无差异_\n"

    # 表格 2: 仅 PROD 存在
    markdown += "\n#### 2️⃣ 仅 PROD 存在的配置 (Extra in PROD)\n"
    if diff.get("only_prod"):
        markdown += "| Key | PROD Value | Note | Suggestion |\n|---|---|---|---|\n"
        for item in diff["only_prod"]:
            markdown += f"| {item['key']} | {item['prod_value']} | {item['note']} | {item['suggestion']} |\n"
    else:
        markdown += "_无差异_\n"

    # 表格 3: 值不匹配
    markdown += "\n#### 3️⃣ 数值不匹配的配置 (Mismatch)\n"
    if diff.get("mismatch"):
        markdown += "| Key | UAT Value | PROD Value | Note | Suggestion |\n|---|---|---|---|---|\n"
        for item in diff["mismatch"]:
            markdown += f"| {item['key']} | {item['uat_value']} | {item['prod_value']} | {item['note']} | {item['suggestion']} |\n"
    else:
        markdown += "_无差异_\n"
        
    return markdown

# ==========================================
# 5. LCEL 编排 (Refined Pipeline)
# ==========================================
github = GitHubService()

# 辅助步骤：包装获取内容的逻辑
# 这里的 x 将包含 repo 和 config_candidates
def fetch_step(x):
    return github.get_contents_for_comparison(x["repo"], x["config_candidates"])

full_chain = (
    # 步骤 1: 整理输入环境上下文
    {
        "repo": lambda x: x["repo"],
        "pr_num": lambda x: x["pr_num"],
        "files": lambda x: github.get_pr_files(x["repo"], x["pr_num"])
    }
    # 步骤 2: LLM 探测配置文件
    | RunnablePassthrough.assign(config_candidates=detector_chain)
    # 步骤 3: 代码逻辑抓取文件内容
    | RunnablePassthrough.assign(configs_to_compare=fetch_step)
    # 步骤 4: 并发对比各个文件
    | RunnablePassthrough.assign(comparison_results=lambda x: comparer_chain.batch(x["configs_to_compare"]))
    # 步骤 5: 渲染与评论 (这里简化处理，假设对第一个文件的比对结果进行渲染展示)
    | RunnablePassthrough.assign(markdown=lambda x: render_3_tables(x["comparison_results"][0]))
    | (lambda x: github.upsert_comment(x["repo"], x["pr_num"], x["markdown"]))
)

# 使用示例
if __name__ == "__main__":
    # 模拟 PR 被触发
    # pr_context = {"repo": "org/my-app", "pr_num": 42}
    # full_chain.invoke(pr_context)
    pass
