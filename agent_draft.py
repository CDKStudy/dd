from typing import List, Dict
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

# ==========================================
# 1. 模拟组件 (如 GitHub API 连接器)
# ==========================================
class GitHubService:
    def list_files(self, pr_address: str) -> List[str]:
        # 调用 GitHub API 获取 PR 中的文件列表
        # GET /repos/{owner}/{repo}/pulls/{pull_number}/files
        return ["src/app.py", "config/uat/app.yaml", "config/prod/app.yaml", "README.md"]

    def fetch_contents(self, config_paths: List[str]) -> Dict[str, Dict]:
        # 抓取 UAT 和 PROD 分支对应的文件内容
        # 伪逻辑：针对每一个 candidate，找到对应的 uat 和 prod 版本
        return {
            "app.yaml": {
                "uat": "api_url: uat.api.com\ntimeout: 5000",
                "prod": "api_url: prod.api.com\ntimeout: 3000"
            }
        }

    def upsert_comment(self, pr_address: str, markdown: str):
        # 发布或更新 PR 评论
        # 使用 GitHub 标识符（Marker）来查找现有评论并更新，避免重复发帖
        print(f"--- Posting to PR {pr_address} ---\n{markdown}")

# ==========================================
# 2. 定义探测链 (Detect Config Files)
# ==========================================
llm = ChatOpenAI(model="gpt-4o")

detector_prompt = ChatPromptTemplate.from_template(
    "你是一个配置专家。请从以下文件列表中识别出哪些是配置文件（如 .yaml, .json, .properties, .conf 等）：\n{files}\n"
    "仅输出一个包含文件路径的 Python 列表字符串。"
)
detector_chain = detector_prompt | llm | JsonOutputParser()

# ==========================================
# 3. 定义对比链 (Compare Configs)
# ==========================================
comparer_prompt = ChatPromptTemplate.from_template(
    "请对比以下 UAT 环境和 PROD 环境的配置内容，找出差异点：\n"
    "UAT 内容:\n{uat_content}\n\n"
    "PROD 内容:\n{prod_content}\n\n"
    "请以严格的 JSON 格式输出差异，包含字段名、UAT值、PROD值和变更类型。"
)
comparer_chain = (
    # 这里通常需要对多个文件进行循环处理，LCEL 中可以使用 .batch()
    comparer_prompt | llm | JsonOutputParser()
)

# ==========================================
# 4. 定义渲染链 (Render Markdown)
# ==========================================
renderer_prompt = ChatPromptTemplate.from_template(
    "根据以下 JSON 格式的差异数据，生成一个美观的 GitHub Markdown 表格以便在 PR 评论中展示：\n{diff}\n"
    "请包含列：Field, UAT Value, PROD Value, Status."
)
renderer_chain = renderer_prompt | llm | StrOutputParser()

# ==========================================
# 5. 主流程编排 (LCEL Orchestration)
# ==========================================
github = GitHubService()

def get_contents_wrapper(inputs):
    # 辅助函数：根据探测到的路径抓取内容
    return github.fetch_contents(inputs["config_candidates"])

# 核心 LCEL 链
full_chain = (
    {
        "pr_addr": RunnablePassthrough(),
        "files": lambda x: github.list_files(x)
    }
    | RunnablePassthrough.assign(config_candidates=detector_chain)
    | RunnablePassthrough.assign(contents=get_contents_wrapper)
    | RunnablePassthrough.assign(diff=lambda x: comparer_chain.batch([
        {"uat_content": v["uat"], "prod_content": v["prod"]} 
        for k, v in x["contents"].items()
    ]))
    | RunnablePassthrough.assign(markdown=renderer_chain)
    | (lambda x: github.upsert_comment(x["pr_addr"], x["markdown"]))
)

# 使用示例
if __name__ == "__main__":
    # 调用入口：输入 PR 地址
    # full_chain.invoke("https://github.com/org/repo/pull/123")
    pass
