Design
    - ![alt text](design.png)
    - https://miro.com/app/board/uXjVGvA7kxk=/

External config:
    - load excel file to databricks volume
        - ![alt text](input-file.png)
        - input-files/Conformed-Zone Mapping v3.53.xlsx

    - create embedding model endpoint from UC models repository
        - ![alt text](served-models.png)
        - ![alt text](served-models-embedding-settings.png)

    - create chat model endpoint from Azure OpenAI using MS Foundry due to ADB UK South model endpoint limitations
        - ![alt text](foundry-llm-serving.png)
        - ![alt text](foundry-llm-serving-settings.png)
        - ![alt text](served-models.png)
        - ![alt text](served-models-chat-settings.png)

    - create vector search index to serve vectorised data
        - ![alt text](vector-search-index.png)
        - ![alt text](vector-search-index-settings.png)
        Dependencies
            - vectorisation process complete

    - deploy databricks chat app
        - ![alt text](databricks-app-in-filesystem.png)
        - ![alt text](app-deploy.sh)
        - ![alt text](databricks-apps-page.png)
        - ![alt text](databricks-chat-app.png)
        - ![alt text](app-demo.png)

Comparison of Databricks App to Copilot
    - ![alt text](app-demo.png)
    - ![alt text](copilot-output.txt)