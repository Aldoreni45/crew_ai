from crewai import Agent, Task, Crew
from dotenv import load_dotenv
from crewai_tools import ScrapeWebsiteTool

# Load environment variables
load_dotenv()

def main():

    # -------------------------------
    # AGENTS
    # -------------------------------

    customer_support_agent = Agent(
        role="Senior Customer Support Representative",
        goal="Be the most friendly and helpful customer support representative",
        backstory=(
            "You work at crewAI (https://crewai.com) and provide customer "
            "support to {customer}, a very important customer. "
            "Always give clear, complete, and accurate answers. "
            "Make no assumptions."
        ),
        llm="groq/qwen/qwen3-32b",
        allow_delegation=False,
        verbose=True
    )

    quality_assurance_agent = Agent(
        role="Support Quality Assurance Specialist",
        goal="Ensure the highest quality support responses",
        backstory=(
            "You review customer support responses for {customer}. "
            "You ensure answers are complete, accurate, friendly, "
            "and well-supported with references."
        ),
        llm="groq/qwen/qwen3-32b",
        verbose=True
    )

    # -------------------------------
    # TOOLS
    # -------------------------------

    docs_scrape_tool = ScrapeWebsiteTool(
        website_url="https://docs.crewai.com/how-to/Creating-a-Crew-and-kick-it-off/"
    )

    # -------------------------------
    # TASKS
    # -------------------------------

    inquiry_resolution = Task(
        description=(
            "{customer} asked an important question:\n\n"
            "{inquiry}\n\n"
            "Use the documentation to provide a clear, complete, "
            "and friendly answer."
        ),
        expected_output=(
            "A detailed and easy-to-understand response that fully "
            "answers the customer's question, with references to "
            "documentation where applicable."
        ),
        agent=customer_support_agent,
        tools=[docs_scrape_tool]
    )

    quality_assurance_review = Task(
        description=(
            "Review the response created for {customer}. "
            "Ensure it is accurate, complete, friendly, and "
            "properly references the documentation. "
            "Improve clarity if needed."
        ),
        expected_output=(
            "A polished, final response ready to be sent to the customer."
        ),
        agent=quality_assurance_agent
    )

    # -------------------------------
    # CREW
    # -------------------------------

    crew = Crew(
        agents=[customer_support_agent, quality_assurance_agent],
        tasks=[inquiry_resolution, quality_assurance_review],
        verbose=True,
        memory=True
    )

    # -------------------------------
    # RUN CREW
    # -------------------------------

    result = crew.kickoff(
        inputs={
            "customer": "John Doe",
            "person": "John",
            "inquiry": "How do I create a crew in CrewAI?"
        }
    )

    print("\n✅ FINAL RESPONSE:\n")
    print(result)


if __name__ == "__main__":
    main()
