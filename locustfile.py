
from locust import HttpUser, task, between


class BankingCopilotUser(HttpUser):

    wait_time = between(1, 2)

    @task
    def test_policy_question(self):

        payload = {
            "question": "What should an employee do if a customer reports an unauthorized transaction?",
            "user_id": "locust_test_user"
        }

        self.client.post(
            "/chat",
            json=payload,
            name="/chat - policy question"
        )

        self.stop()
