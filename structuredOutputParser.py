from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

schema = [
    ResponseSchema(name='Fact_1', description='fact 1 about the topic'),
    ResponseSchema(name='Fact_2', description='fact 2 about the topic'),
    ResponseSchema(name='Fact_3', description='fact 3 about the topic')
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template='Give 3 facts about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction' : parser.get_format_instructions()}
)

# prompt = template.invoke({'topic': 'batman'})

# result = model.invoke(prompt)
# parsed_result = parser.parse(result.content[0]['text'])

# print(parsed_result)

chain = template | model | parser

result = chain.invoke({'topic': 'batman'})
print(result)