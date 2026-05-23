"""生成游戏流程图"""
from lying_man.graph import WerewolfGraph

def generate_graph_image():
    graph = WerewolfGraph(player_count=8)
    workflow = graph.build()

    # 生成Mermaid图
    mermaid_code = workflow.get_graph().draw_mermaid()
    with open("/data/Workspace/airelearn/Day014/python/lying_man/graph.mmd", "w") as f:
        f.write(mermaid_code)
    print("Mermaid图已保存到 graph.mmd")
    print("请访问 https://mermaid.live 编辑查看")
    
    png_bytes = workflow.get_graph().draw_mermaid_png()
    with open("/data/Workspace/airelearn/Day014/python/lying_man/graph.png", "wb") as f:
        f.write(png_bytes)
    print("流程图已保存到 graph.png")

if __name__ == "__main__":
    generate_graph_image()
