# 狼人杀游戏流程状态图

## 完整游戏流程图

```mermaid
stateDiagram-v2
    [*] --> NOT_STARTED

    NOT_STARTED --> INITIALIZING: 开始游戏

    INITIALIZING --> NIGHT_PHASE: 初始化完成
    note right of INITIALIZING
        - 分发角色
        - 创建玩家Agent
        - 设置游戏状态
    end note

    state NIGHT_PHASE {
        [*] --> NIGHT_START
        NIGHT_START --> FIRST_NIGHT_CHECK: 第一晚判定

        state FIRST_NIGHT_CHECK {
            [*] --> HAS_CUPID
            HAS_CUPID --> CUPID_LINK: 存在丘比特
            HAS_CUPID --> NO_CUPID: 无丘比特
            NO_CUPID --> HAS_WILD_CHILD: 存在野孩子
            HAS_WILD_CHILD --> WILD_CHILD_IDOL: 选择偶像
            WILD_CHILD_IDOL --> [*]
            NO_CUPID --> NO_WILD_CHILD: 无野孩子
            NO_WILD_CHILD --> [*]
        }

        FIRST_NIGHT_CHECK --> WOLF_DISCUSS: 狼人商讨
        WOLF_DISCUSS --> WOLF_KILL: 达成共识

        state WOLF_KILL {
            [*] --> WOLF_PROPOSAL
            WOLF_PROPOSAL --> WOLF_CONSENSUS: 共识达成
            WOLF_PROPOSAL --> WOLF_RANDOM: 无法共识
            WOLF_CONSENSUS --> [*]
            WOLF_RANDOM --> [*]
        }

        WOLF_KILL --> WOLF_BEAUTY: 狼美人魅惑
        WOLF_BEAUTY --> SEER_CHECK: 预言家查验
        SEER_CHECK --> FOX_CHECK: 狐狸查验
        FOX_CHECK --> WITCH_HEAL: 女巫救人
        WITCH_HEAL --> WITCH_POISON: 女巫毒人
        WITCH_POISON --> GUARDIAN_PROTECT: 守卫守护
        GUARDIAN_PROTECT --> FLUTIST_CHARM: 吹笛人迷惑
        FLUTIST_CHARM --> HUNTER_READY: 猎人待命
        HUNTER_READY --> NIGHT_END: 结算
    }

    NIGHT_PHASE --> DAY_PHASE: 天亮

    state DAY_PHASE {
        [*] --> DAY_START
        DAY_START --> CHECK_WIN: 检查胜负
        CHECK_WIN --> SHERIFF_CHECK: 第一天

        state SHERIFF_CHECK {
            [*] --> NEED_ELECTION: 第一天
            NEED_ELECTION --> SHERIFF_ELECTION: 进行竞选
            SHERIFF_ELECTION --> SHERIFF_RESULT: 投票结束
            SHERIFF_RESULT --> SPEECH_ORDER: 确定警长
            SPEECH_RESULT --> [*]
            NEED_ELECTION --> NO_ELECTION: 非第一天
            NO_ELECTION --> [*]
        }

        SHERIFF_CHECK --> SPEECH: 日常发言
        SPEECH --> WOLF_EXPLODE_CHECK: 检查自爆
        WOLF_EXPLODE_CHECK --> VOTING: 无自爆

        state WOLF_EXPLODE_CHECK {
            [*] --> NO_EXPLODE: 无狼人自爆
            NO_EXPLODE --> [*]
        }

        SPEECH --> EXPLODE_NIGHT: 有白狼王自爆
        EXPLODE_NIGHT --> NIGHT_PHASE: 进入夜晚

        VOTING --> VOTE_RESULT: 统计票数

        state VOTE_RESULT {
            [*] --> SINGLE_PLURALITY: 单一最高票
            SINGLE_PLURALITY --> ELIMINATE: 处决玩家
            SINGLE_PLURALITY --> TIE: 平票
            TIE --> [*]: 无人出局
            ELIMINATE --> IDIOT_CHECK: 白痴检查
            IDIOT_CHECK --> [*]: 翻牌免死
        }
    }

    VOTE_RESULT --> CHECK_WIN: 检查胜负
    CHECK_WIN --> GAME_OVER: 胜负已定
    CHECK_WIN --> NIGHT_PHASE: 继续游戏

    state GAME_OVER {
        [*] --> GOOD_WIN: 好人胜利
        [*] --> WOLF_WIN: 狼人胜利
        [*] --> NEUTRAL_WIN: 第三方胜利
    }

    GAME_OVER --> [*]
```

## 夜间流程详细图

```mermaid
flowchart TD
    A1[第一晚判定] --> A{存在丘比特?}
    A -->|是| B[丘比特连线]
    A -->|否| C{存在野孩子?}
    C -->|是| D[野孩子选择偶像]
    C -->|否| E[进入狼人环节]

    B --> D
    D --> E

    E --> F[狼人商讨]
    F --> G{达成共识?}
    G -->|是| H[确定刀人目标]
    G -->|否| I[按多数投票决定]
    I --> H

    H --> J[狼美人魅惑]
    J --> K[预言家查验]
    K --> L[狐狸查验]
    L --> M[女巫救人]
    M --> N[女巫毒人]
    N --> O[守卫守护]
    O --> P[吹笛人迷惑]
    P --> Q[猎人待命]
    Q --> R[夜晚结算]
```

## 胜负判定流程

```mermaid
flowchart TD
    A[胜负判定检查] --> B{人狼链存活到最后?}
    B -->|是| C[第三方胜利]
    B -->|否| D{吹笛人迷惑所有人?}
    D -->|是| C
    D -->|否| E{狼人全部死亡?}
    E -->|是| F[好人胜利]
    E -->|否| G{好人全部死亡?}
    G -->|是| H[狼人胜利]
    G -->|否| I[游戏继续]
```

## 角色技能触发顺序

| 顺序 | 角色 | 技能 | 说明 |
|------|------|------|------|
| 1 | 丘比特 | 连线情侣 | 仅第一晚 |
| 2 | 野孩子 | 选择偶像 | 仅第一晚 |
| 3 | 狼人 | 刀人 | 共识机制 |
| 4 | 狼美人 | 魅惑 | 死亡带走目标 |
| 5 | 预言家 | 查验 | 可查验恶灵骑士 |
| 6 | 狐狸 | 查验 | 有狼人则失去技能 |
| 7 | 女巫 | 解药/毒药 | 第一晚可自救 |
| 8 | 守卫 | 守护 | 不能连续守护同一人 |
| 9 | 吹笛人 | 迷惑 | 迷惑所有玩家获胜 |
| 10 | 猎人 | 开枪 | 死亡时立即选择 |

## 特殊状态处理

| 场景 | 处理方式 |
|------|----------|
| 白狼王自爆 | 白天任意阶段可自爆，带走一人后进入夜晚 |
| 恶灵骑士被查验 | 显示为好人，但次日反伤预言家 |
| 恶灵骑士被毒 | 女巫死亡 |
| 恶灵骑士被刀 | 免疫狼刀 |
| 白痴被投票 | 翻牌免死，失去投票权 |
| 人狼链殉情 | 一人死亡，另一方立即死亡 |
| 守卫守护目标被刀 | 若女巫也救该目标，死亡 |
