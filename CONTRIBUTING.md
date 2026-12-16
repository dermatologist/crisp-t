# 🌟 Contributing to CRISP-T

Thank you for your interest in contributing to CRISP-T! We welcome contributions from everyone. 🎉

## 📋 Quick Guidelines

- 🔄 **Branch Strategy**: We use [Git Flow](https://www.atlassian.com/git/tutorials/comparing-workflows/gitflow-workflow)
- ✅ **PR Target**: Submit pull requests to the `develop` branch 
- 🐛 **Issues**: Use [GitHub Issues](https://github.com/dermatologist/crisp-t/issues) for bug reports and feature requests

---

## 🚀 Getting Started

### 1️⃣ Fork & Clone

```bash
# Fork the repository on GitHub, then clone it
git clone https://github.com/your-username/crisp-t.git
cd crisp-t

# Add upstream remote
git remote add upstream https://github.com/dermatologist/crisp-t.git
```

### 2️⃣ Create a Feature Branch

```bash
# Create a new branch with a meaningful name (include issue # if applicable)
git checkout -b feature/issue-123-description develop

# Keep it clean!
git clean -df
git pull --rebase upstream develop
```

> 💡 **Tip**: One branch = one feature/fix. Keep your changes focused!

### 3️⃣ Push to Your Fork

```bash
# Push as a backup
git push origin feature/issue-123-description
```

### 4️⃣ Start Coding 🎨

- ✨ Follow existing code conventions and style
- 🧪 Write tests for new functionality
- ✅ Ensure all tests pass before submitting

### 5️⃣ Commit Your Changes

```bash
# Write clear, descriptive commit messages
git commit -m "feat: add new analysis feature for temporal data"
```

> ⚠️ **Never leave commit messages blank!** Be detailed and clear.

### 6️⃣ Sync with Upstream

```bash
# Update your branch with latest changes
git pull --rebase upstream develop
```

### 7️⃣ Squash Commits (Optional but Recommended)

```bash
# Clean up your commit history
git checkout develop
git pull --rebase upstream develop
git merge --squash feature/issue-123-description
git commit -m "feat: concise description of the feature"

# Push to your fork
git push
```

### 8️⃣ Submit a Pull Request 🎯

1. Click **"Pull Request"** on GitHub
2. Select **`develop`** as the base branch
3. Click **"Create pull request"**
4. Add a **meaningful title** and **detailed description**
5. Click **"Create pull request"** again

🙏 **Thank you!** We'll review your PR as soon as possible. We love pull requests!

---

## 📞 Questions or Feedback?

Feel free to reach out via:

- 💬 **GitHub Issues** for technical questions
- 📧 **Email**: Check the maintainer's profile page

---

## 🎯 Best Practices

- ✅ Keep commits atomic and focused
- ✅ Write meaningful commit messages
- ✅ Include tests with your changes
- ✅ Update documentation when needed
- ✅ Be respectful and collaborative

Happy coding! 🚀✨
