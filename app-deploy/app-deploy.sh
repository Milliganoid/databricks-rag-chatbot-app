
databricks auth login --host https://adb-3918166007365649.9.azuredatabricks.net #no proxy, no corp network

databricks sync . /Workspace/Users/s450968@cybg.com/vmmapping-chatbot-dash-app-json

#easier to do this via ui to allow resource assignment and permissions
databricks apps create vmmapping-chatbot-app-json --budget-policy-id <id> --compute-size <size> 

databricks apps deploy --source-code-path /Workspace/Users/s450968@cybg.com/vmmapping-chatbot-dash-app-json

databricks apps start

databricks apps stop