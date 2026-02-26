from typing import List, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

# ==========================================
# 1. 详细的 GitHub 服务模拟
# ==========================================
class GitHubService:
    def collect_file_list(self, pr_context: dict) -> dict:
        """
        输入: {"repo": "xx", "pr_number": 123, ...}
        调用 Github API 获取该 PR 修改的所有文件列表
        """
        repo = pr_context.get("repo")
        # 注意：用户原文使用的是 pr_number，我之前的变量名是 pr_num，这里统一按用户习惯
        pr_number = pr_context.get("pr_number")
        
        # 伪代码: 请求 Github API
        # files = github_api.get_pr_files(repo, pr_number)
        print(f"Fetching files for {repo} PR #{pr_number}...")
        
        # 假设返回的是文件路径列表
        all_files = ["src/main.py", "config/app-config.yaml", "env/uat.properties", "README.md"]
        
        # 返回包括列表和上下文，方便后续流程使用 pr_context 中的 repo 等信息
        return {"all_files": all_files, "pr_context": pr_context}

    def get_contents_for_comparison(self, repo: str, config_candidates: List[str]) -> List[Dict[str, Any]]:
        configs_to_compare = []
        for file_path in config_candidates:
            # 伪代码：根据文件路径从不同分支抓取代码
            # uat_content = github_api.get_file_content(repo, path=file_path, ref="uat")
            # prod_content = github_api.get_file_content(repo, path=file_path, ref="prod")
            
            print(f"Fetching UAT/PROD contents for: {file_path}")
            configs_to_compare.append({
                "file_path": file_path,
                "uat_content": "flags:\n  maxNumWorkers: 20\n  region: europe-west2", 
                "prod_content": "flags:\n  maxNumWorkers: 10\n  region: europe-west1", 
            })
        return configs_to_compare

    def upsert_comment(self, repo: str, pr_number: int, markdown: str):
        print(f"--- Posting to {repo} PR #{pr_number} ---\n{markdown}")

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

# 核心 LCEL 链
full_chain = (
    # 步骤 1: 收集文件列表，输出包含 {'all_files': [...], 'pr_context': {...}}
    github.collect_file_list
    # 步骤 2: LLM 探测。注意：这里需要手动映射 all_files 到 detector_prompt 期望的 files 键
    | RunnablePassthrough.assign(
        config_candidates=lambda x: detector_chain.invoke({"files": x["all_files"]})
    )
    # 步骤 3: 抓取文件内容
    | RunnablePassthrough.assign(
        configs_to_compare=lambda x: github.get_contents_for_comparison(
            x["pr_context"]["repo"], 
            x["config_candidates"]
        )
    )
    # 步骤 4: 并发对比
    | RunnablePassthrough.assign(
        comparison_results=lambda x: comparer_chain.batch(x["configs_to_compare"])
    )
    # 步骤 5: 渲染与评论
    | RunnablePassthrough.assign(
        markdown=lambda x: render_3_tables(x["comparison_results"][0])
    )
    | (lambda x: github.upsert_comment(
        x["pr_context"]["repo"], 
        x["pr_context"]["pr_number"], 
        x["markdown"]
    ))
)

# 使用示例
if __name__ == "__main__":
    pr_input = {"repo": "org/my-app", "pr_number": 42}
    # full_chain.invoke(pr_input)
    pass
