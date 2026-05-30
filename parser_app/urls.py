from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("upload/", views.upload, name="upload"),
    path("result/<str:session_id>/", views.result, name="result"),
    path("download/<str:session_id>/", views.download, name="download"),
]
