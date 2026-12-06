---
title: 个人知识库使用说明
tags: [guide, knowledge]
summary: 个人 Markdown 知识库的目录约定、笔记格式与自动索引说明
---

# 个人知识库（`knowledge/`）

这里是你的纯 Markdown 个人知识库目录（唯一真相源，可直接用 VS Code / Obsidian 编辑并纳入 Git 管理）。

## 目录建议

你可以按主题自由建子目录，系统会自动递归扫描并按目录分组生成 `knowledge/index.md`：

- `knowledge/nju/`：校园办事、选课、报销、助研等攻略与归档
- `knowledge/courses/`：课程笔记、作业总结、公式与知识点
- `knowledge/tech/`：编程、环境配置、报错排查手册
- `knowledge/reading/`：论文精读、书籍摘录与灵感笔记

## 推荐笔记格式

每篇 `.md` 文件开头可写可选的 YAML frontmatter（不写也能正常索引，会自动取首个 `# 标题` 或文件名）：

```markdown
---
title: 标题
tags: [标签1, 标签2]
summary: 一句话摘要
---

# 一级标题

正文内容……
```

## 索引与溯源机制

- `knowledge/index.md` 由系统全自动生成，请勿手动编辑（手写说明放在本文件 `README.md` 中）。
- 底层检索索引保存在 `.assistant/knowledge.db`（已加入 `.gitignore`，不进 Git，随时可删可重建）。
- 在网页端点击顶栏 **「知识库」** 可浏览目录、搜索中文关键词或点击 **「刷新索引」**；在聊天中引用知识库内容时，助手会自动附带 `[来源: knowledge/路径:起始行-结束行]`，点击即可高亮定位原文。
