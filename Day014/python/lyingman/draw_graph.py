"""生成游戏流程图"""
from lyingman.graph import WerewolfGraph

def generate_graph_image():
    graph = WerewolfGraph(player_count=8)
    graph.build()

    # 生成PNG图片
    png_bytes = graph.get_graph().draw_mermaid_png()
    with open("/data/Workspace/airelearn/Day014/python/lyingman/graph.png", "wb") as f:
        f.write(png_bytes)
    print("流程图已保存到 graph.png")

if __name__ == "__main__":
    generate_graph_image()
