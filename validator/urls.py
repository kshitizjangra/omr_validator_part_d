from django.urls import path

from . import views

urlpatterns = [
    path("dashboard/", views.dashboard, name="dashboard"),
    path("review/<int:section_id>/", views.review, name="review"),
    path("stats/", views.stats, name="stats"),
    path("export/", views.export_json, name="export"),
    path("qwen3vl/", views.qwen3vl_dashboard, name="qwen3vl_dashboard"),
    path("qwen3vl/<str:folder>/<str:sheet>/", views.qwen3vl_detail, name="qwen3vl_detail"),
    path("finetune/", views.finetune_dashboard, name="finetune_dashboard"),
    path("finetune/<str:folder>/<str:sheet>/", views.finetune_detail, name="finetune_detail"),
    path("finetune/<str:folder>/<str:sheet>/save/", views.finetune_save, name="finetune_save"),
]
