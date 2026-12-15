import unittest

from agent.identity import NOVA_NAME, identity_lines, identity_sentence


class NovaIdentityTests(unittest.TestCase):
    def test_identity_facts_do_not_expose_product_version(self):
        facts = "\n".join(identity_lines())
        sentence = identity_sentence()

        self.assertIn(f"Name: {NOVA_NAME}", facts)
        self.assertNotIn("2.3", facts)
        self.assertNotIn("2.3", sentence)
        self.assertNotIn("version", facts.casefold())
        self.assertNotIn("version", sentence.casefold())


if __name__ == "__main__":
    unittest.main()
