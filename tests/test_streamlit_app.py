"""Streamlit smoke tests for the T13 demo flow."""

from streamlit.testing.v1 import AppTest


APP_SOURCE = '''
from ui.streamlit_app import main


class FakeAPI:
    def create_user(self, username):
        return {"id": f"user-{username}", "username": username}

    def list_knowledge_bases(self, user_id):
        return [{
            "id": f"kb-{user_id}",
            "name": "Technical docs",
            "description": "Demo knowledge base",
        }]

    def create_knowledge_base(self, *args, **kwargs):
        raise AssertionError("not used")

    def list_documents(self, user_id, knowledge_base_id):
        assert knowledge_base_id == f"kb-{user_id}"
        return []

    def list_experiments(self, user_id):
        return []


main(FakeAPI())
'''


def test_user_selection_reveals_document_and_qa_pages() -> None:
    app = AppTest.from_string(APP_SOURCE, default_timeout=5).run()

    assert not app.exception
    assert app.title[0].value == "RAG 技术文档问答系统"
    assert any("请先在左侧创建或选择" in info.value for info in app.info)

    app.text_input(key="new_username").input("alice")
    app.button[0].click().run()

    assert not app.exception
    assert any(item.value == "Technical docs" for item in app.subheader)
    assert [tab.label for tab in app.tabs] == ["文档管理", "知识库问答", "实验矩阵"]
    assert any("当前知识库还没有文档" in info.value for info in app.info)
    assert any("至少需要一篇状态为“就绪”" in info.value for info in app.info)
