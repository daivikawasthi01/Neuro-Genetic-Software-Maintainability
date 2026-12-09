# Builds the React app; the API image serves it (see docker-compose.yml).
FROM node:22-alpine AS build
WORKDIR /web
COPY webapp/frontend/package.json webapp/frontend/package-lock.json ./
RUN npm ci
COPY webapp/frontend/ ./
RUN npm run build

FROM changeradar-api
COPY --from=build /web/dist /app/webapp/frontend/dist
