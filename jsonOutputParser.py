from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

parser = JsonOutputParser()

template = PromptTemplate(
    template='Give name, age, address of a fictional person \n {format_instruction}',
    input_variables=[],
    partial_variables={'format_instruction' : parser.get_format_instructions()}
)

prompt = template.format()

# print(prompt)

# result = model.invoke(prompt)
# parsed_result = parser.parse(result.content[0]["text"])
# print(parsed_result)
# print(type(parsed_result))


chain = template | model | parser  
result = chain.invoke({})
print(result)