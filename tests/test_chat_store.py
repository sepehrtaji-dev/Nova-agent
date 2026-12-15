import tempfile
import unittest
from pathlib import Path

from storage.chat_store import ChatStore


class ChatStoreTests(unittest.TestCase):
    def test_messages_are_isolated_between_chats_and_restore_attachments(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ChatStore(Path(directory) / "chats.sqlite3")
            first = store.create_chat()
            second = store.create_chat()

            store.add_message(
                first, "user", "Hello Nova", ["/tmp/notes.txt"],
                context="Hello Nova\\n\\n[Attached File: notes.txt] private document context"
            )
            store.add_message(first, "assistant", "Hello! How can I help?")
            store.add_message(second, "user", "A separate conversation")

            first_messages = store.get_messages(first)
            second_messages = store.get_messages(second)

            self.assertEqual(
                [item["role"] for item in first_messages],
                ["user", "assistant"],
            )
            self.assertEqual(first_messages[0]["attachments"], ["/tmp/notes.txt"])
            self.assertIn("private document context", first_messages[0]["context"])
            self.assertEqual(len(second_messages), 1)
            self.assertEqual(second_messages[0]["content"], "A separate conversation")

    def test_full_conversation_context_preserves_tool_calls_and_isolates_chats(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ChatStore(Path(directory) / "chats.sqlite3")
            first = store.create_chat()
            second = store.create_chat()
            context = [
                {"role": "user", "content": "Create a file"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "create_file", "arguments": {"path": "demo.py"}},
                    }],
                },
                {"role": "tool", "tool_call_id": "call-1", "content": "Created demo.py"},
                {"role": "assistant", "content": "Created and verified demo.py"},
            ]

            store.save_conversation_context(first, context)

            self.assertEqual(store.get_conversation_context(first), context)
            self.assertEqual(store.get_conversation_context(second), [])

            # A later update replaces only this chat's saved model context.
            updated = context + [{"role": "assistant", "content": "One more turn"}]
            store.save_conversation_context(first, updated)
            self.assertEqual(store.get_conversation_context(first), updated)
            self.assertEqual(store.get_conversation_context(second), [])

    def test_execution_state_is_persisted_and_isolated_between_chats(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ChatStore(Path(directory) / "chats.sqlite3")
            first = store.create_chat()
            second = store.create_chat()
            state = {
                "last_run_state": {
                    "goal": "Build a calculator",
                    "status": "completed",
                    "completed": True,
                },
                "last_plan": {"steps": [{"description": "Run tests", "status": "completed"}]},
            }

            store.save_execution_state(first, state)

            self.assertEqual(store.get_execution_state(first), state)
            self.assertEqual(store.get_execution_state(second), {})

            store.save_execution_state(first, {
                "last_run_state": {"goal": "Build a calculator", "status": "needs_attention"},
            })
            self.assertEqual(
                store.get_execution_state(first)["last_run_state"]["status"],
                "needs_attention",
            )
            self.assertEqual(store.get_execution_state(second), {})

    def test_execution_state_is_deleted_with_its_chat(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ChatStore(Path(directory) / "chats.sqlite3")
            chat_id = store.create_chat()
            store.save_execution_state(chat_id, {
                "last_run_state": {"goal": "Temporary task", "completed": True},
            })

            self.assertTrue(store.delete_chat(chat_id))
            self.assertEqual(store.get_execution_state(chat_id), {})

    def test_user_message_does_not_choose_chat_title(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ChatStore(Path(directory) / "chats.sqlite3")
            chat_id = store.create_chat()
            store.add_message(chat_id, "user", "  Help me build Nova  ")

            chat = next(item for item in store.list_chats() if item["id"] == chat_id)
            self.assertEqual(chat["title"], "New chat")
            self.assertEqual(chat["message_count"], 1)

            self.assertTrue(store.set_chat_title(chat_id, "Nova project planning"))
            renamed = next(item for item in store.list_chats() if item["id"] == chat_id)
            self.assertEqual(renamed["title"], "Nova project planning")

    def test_deleting_chat_cascades_to_messages(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ChatStore(Path(directory) / "chats.sqlite3")
            chat_id = store.create_chat()
            store.add_message(chat_id, "user", "Temporary chat")

            self.assertTrue(store.delete_chat(chat_id))
            self.assertEqual(store.get_messages(chat_id), [])
            self.assertFalse(store.delete_chat(chat_id))


if __name__ == "__main__":
    unittest.main()
