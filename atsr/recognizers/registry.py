"""注册支持的识别器适配器；各加载器核验实际模型权重及原生输入。"""
from .composer import Composer
from .mpgcn import MPGcnVolleyball

RECOGNIZERS = {"mpgcn_volleyball": MPGcnVolleyball, "composer_volleyball": Composer.load}
